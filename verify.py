# coding: utf-8
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
import numpy as np
import argparse
import csv
import os
import sys
import warnings
import multiprocessing as mp
import traceback
from itertools import zip_longest
from pathlib import Path
warnings.filterwarnings('ignore')

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "2")

model_names = ['inception_v3', 'inception_v4', 'inception_resnet_v2', 'resnet_v1_50', 'resnet_v1_152',
               'resnet_v2_50', 'resnet_v2_152', 'vgg_16', 'vgg_19', 'adv_inception_v3', 'adv_inception_resnet_v2',
               'ens3_adv_inception_v3', 'ens4_adv_inception_v3', 'ens_adv_inception_resnet_v2']

def image_ids(folder):
    paths = list(Path(folder).iterdir())
    if not paths or any(not p.is_file() or p.suffix.lower() not in ('.png', '.jpg', '.bmp')
                        or not p.stem.isdigit() for p in paths):
        raise ValueError('Expected only numeric image filenames in ' + str(folder))
    if len({int(p.stem) for p in paths}) != len(paths):
        raise ValueError('Duplicate numeric image IDs in ' + str(folder))
    return sorted((p.stem for p in paths), key=int)


def validate_pairs(clean, adv, count):
    ids = image_ids(clean)
    if ids != image_ids(adv) or len(ids) != count:
        raise ValueError('Clean and adversarial IDs must match and have one label each')


def paired_batches(loader, clean, adv, size, batch_size):
    for a, b in zip_longest(loader(clean, size, batch_size), loader(adv, size, batch_size)):
        if a is None or b is None:
            raise ValueError('Missing batch')
        x, names, y = a
        z, other, labels = b
        if ([Path(n).stem for n in names] != [Path(n).stem for n in other]
                or not np.array_equal(y, labels) or not len(x) == len(z) == len(y) == len(names)):
            raise ValueError('Mismatched image or label batch')
        yield x, z, y


def metrics(clean, adv, labels):
    clean, adv, labels = map(np.asarray, (clean, adv, labels))
    if labels.ndim != 1 or not labels.size or clean.shape != labels.shape or adv.shape != labels.shape:
        raise ValueError('Expected equal nonempty prediction and label vectors')
    return dict(n=len(labels), ori_accuracy=np.mean(clean == labels),
                adv_accuracy=np.mean(adv == labels), asr=np.mean(adv != labels),
                prediction_change=np.mean(clean != adv))


def _verify_worker(model_name, ori_image_path, adv_image_path, queue):
    """
    Runs entirely inside a CHILD process. Imports TensorFlow only here,
    not in the parent, so the parent never touches CUDA/GPU memory at
    all. If this process gets OOM-killed by the OS, only this child
    dies -- the parent stays alive and moves on to the next model.
    """
    try:
        import numpy as np
        import tensorflow as tf
        import utils

        checkpoint_path = utils.checkpoint_paths[model_name]

        if not os.path.exists(checkpoint_path) and not tf.train.checkpoint_exists(checkpoint_path):
            queue.put((model_name, 'error', "Checkpoint not found: {}".format(checkpoint_path)))
            return

        if model_name in ('adv_inception_v3', 'ens3_adv_inception_v3', 'ens4_adv_inception_v3'):
            model_arch = 'inception_v3'
        elif model_name in ('adv_inception_resnet_v2', 'ens_adv_inception_resnet_v2'):
            model_arch = 'inception_resnet_v2'
        else:
            model_arch = model_name

        num_classes = 1000 + utils.offset[model_arch]

        graph = tf.Graph()
        with graph.as_default():
            network_fn = utils.nets_factory.get_network_fn(
                model_arch, num_classes=num_classes, is_training=False)

            image_preprocessing_fn = utils.normalization_fn_map[model_arch]
            image_size = utils.image_size[model_arch]

            validate_pairs(ori_image_path, adv_image_path, len(utils.ground_truth))
            INFERENCE_CHUNK = 20
            image_ph = tf.placeholder(dtype=tf.float32, shape=[INFERENCE_CHUNK, image_size, image_size, 3])
            logits, _ = network_fn(image_ph)
            predictions = tf.argmax(logits, 1)

            def run_chunked(images, sess):
                """Feed images through the graph in fixed-size INFERENCE_CHUNK
                pieces, zero-padding the final partial piece, and return
                predictions trimmed back to len(images)."""
                out = []
                for start in range(0, len(images), INFERENCE_CHUNK):
                    chunk = images[start:start + INFERENCE_CHUNK]
                    n = len(chunk)
                    if n < INFERENCE_CHUNK:
                        pad = np.zeros((INFERENCE_CHUNK - n,) + chunk.shape[1:], dtype=chunk.dtype)
                        chunk = np.concatenate([chunk, pad], axis=0)
                    pres = sess.run(predictions, feed_dict={image_ph: chunk})
                    out.extend(pres[:n])
                return out

            gpu_config = tf.ConfigProto()
            gpu_config.gpu_options.allow_growth = True
            gpu_config.allow_soft_placement = True

            ori_pre, adv_pre, ground_truth = [], [], []

            with tf.Session(graph=graph, config=gpu_config) as sess:
                sess.run(tf.global_variables_initializer())
                saver = tf.train.Saver()
                saver.restore(sess, checkpoint_path)

                for clean, adv, labels in paired_batches(utils.load_image, ori_image_path,
                                                         adv_image_path, image_size, INFERENCE_CHUNK):
                    ori_pre.extend(run_chunked(image_preprocessing_fn(clean), sess))
                    adv_pre.extend(run_chunked(image_preprocessing_fn(adv), sess))
                    ground_truth.extend(labels)

        if len(ground_truth) != len(utils.ground_truth):
            raise ValueError('Incomplete evaluation')
        labels = np.asarray(ground_truth) - int(num_classes == 1000)
        queue.put((model_name, 'ok', metrics(ori_pre, adv_pre, labels)))

    except Exception:
        queue.put((model_name, 'error', traceback.format_exc()))

def run_one_model(model_name, ori_path, adv_path, timeout_seconds=1800):

    ctx = mp.get_context('spawn')  # 'spawn' is the safe choice for CUDA/TF
    queue = ctx.Queue()
    proc = ctx.Process(target=_verify_worker, args=(model_name, ori_path, adv_path, queue))
    proc.start()
    proc.join(timeout_seconds)

    if proc.is_alive():
        proc.terminate()
        proc.join()
        return {'status': 'timeout', 'detail': 'exceeded {}s'.format(timeout_seconds)}

    if not queue.empty():
        _, status, payload = queue.get()
        return {'status': status, 'detail': payload}

    return {'status': 'crashed', 'detail': 'exit code {} (likely OOM/driver kill, no Python exception raised)'.format(proc.exitcode)}

def main(ori_path='./dataset/images/', adv_path='./adv/SAFA/', output_file='./log.csv', timeout_seconds=1800):
    with open(Path(__file__).with_name('labels.txt')) as labels:
        validate_pairs(ori_path, adv_path, len(labels.read().splitlines()))
    adv_successrates = []

    with open(output_file, 'a+', newline='') as f:
        writer = csv.writer(f)
        writer.writerow([adv_path])
        writer.writerow(model_names)
        f.flush()

        for model_name in model_names:
            print(model_name)
            sys.stdout.flush()

            outcome = run_one_model(model_name, ori_path, adv_path, timeout_seconds)

            if outcome['status'] == 'ok':
                m = outcome['detail']
                print('N={n} clean={ori_accuracy:.2%} adv={adv_accuracy:.2%} '
                      'ASR={asr:.2%} prediction_change={prediction_change:.2%}'.format(**m))
                result = '{:.1%}'.format(m['asr'])

            elif outcome['status'] == 'na':
                print('  N/A: {}'.format(outcome['detail']))
                result = 'N/A'

            elif outcome['status'] == 'timeout':
                print('  TIMEOUT: {}'.format(outcome['detail']))
                result = 'Timeout'

            else:  # 'crashed' or 'error'
                print('  {}: {}'.format(outcome['status'].upper(), outcome['detail']))
                result = 'Error'

            sys.stdout.flush()

            adv_successrates.append(result)
            writer.writerow([model_name, result])
            f.flush()

        writer.writerow(adv_successrates)
        f.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ori_path', default='./dataset/images/')
    parser.add_argument('--adv_path', default='./adv/SAFA/')
    parser.add_argument('--output_file', default='./log.csv')
    parser.add_argument('--timeout', type=int, default=1800, help='per-model timeout in seconds')
    args = parser.parse_args()
    main(args.ori_path, args.adv_path, args.output_file, args.timeout)