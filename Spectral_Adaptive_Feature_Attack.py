# coding: utf-8
import argparse
import time
from dls_audit import (DLS_MODES, IMAGE_MODE, ZSCORE_MODE, calibration_from_scores,
                       calibration_record, image_cv, score_maps, select_layers)
import json
import os
import random
import gc
import importlib
from pathlib import Path

import numpy as np
from scipy.fftpack import dctn, idctn
from scipy import ndimage
from PIL import Image
utils = None


def _resnet_layers(model, units, target):
    return [model + '/' + block + '/bottleneck_v1/Relu'
            for block in ['block4/unit_3'] + ['block3/unit_%d' % u for u in units] + [target]]

CANDIDATE_LAYERS_BY_MODEL = {
    'inception_v3': ['InceptionV3/InceptionV3/' + block + '/concat' for block in
                     ['Mixed_6c', 'Mixed_6b', 'Mixed_6a', 'Mixed_5d', 'Mixed_5c']],
    'resnet_v1_152': _resnet_layers('resnet_v1_152', [29, 19, 9], 'block2/unit_7'),
    'vgg_16': ['vgg_16/' + p + '/Relu' for p in
               ['conv5/conv5_3', 'conv5/conv5_2', 'conv5/conv5_1',
                'conv4/conv4_3', 'conv4/conv4_2']],
    'vgg_19': ['vgg_19/' + p + '/Relu' for p in
               ['conv5/conv5_4', 'conv5/conv5_2', 'conv5/conv5_1',
                'conv4/conv4_4', 'conv4/conv4_2']],
}


def normalize(array, opt=2):
    array = np.asarray(array, dtype=np.float32)
    if opt == 0:
        return array
    axes = tuple(range(1, array.ndim))
    if opt == 1:
        denom = np.sum(np.abs(array), axis=axes, keepdims=True)
    elif opt == 2:
        denom = np.sqrt(np.sum(np.square(array), axis=axes, keepdims=True))
    else:
        raise ValueError('Normalization opt must be 0, 1 or 2')
    return array / np.maximum(denom, 1e-12)

def layer_cv(weight_arr):
    a = np.abs(np.asarray(weight_arr, dtype=np.float64))
    return float(a.std() / (a.mean() + 1e-12))

def select_layers_by_cv(weight_arrays, k, target_idx):
    if target_idx != len(weight_arrays) - 1:
        raise ValueError('The target must be the shallowest/final candidate')
    if not 1 <= k <= len(weight_arrays):
        raise ValueError('K must be in [1, number of candidates]')
    scores = [layer_cv(w) for w in weight_arrays]
    ranked = sorted(range(target_idx), key=lambda i: (-scores[i], i))
    return sorted(ranked[:k - 1] + [target_idx])


def group_by_selection(selections):
    groups = {}
    for i, sel in enumerate(selections):
        groups.setdefault(tuple(sel), []).append(i)
    return [(list(key), np.asarray(groups[key], dtype=np.int64)) for key in sorted(groups)]


def _avgpool_to(feat, out_hw):
    feat = np.asarray(feat, dtype=np.float32)
    b, h, w, c = feat.shape
    oh, ow = map(int, out_hw)
    if not (1 <= oh <= h and 1 <= ow <= w):
        raise ValueError('CLCA needs a shallower map at least as large as the deeper map')
    if (h, w) == (oh, ow):
        return feat
    if h % oh == 0 and w % ow == 0:
        return feat.reshape(b, oh, h // oh, ow, w // ow, c).mean(axis=(2, 4))
    result = np.empty((b, oh, ow, c), dtype=np.float32)
    for y in range(oh):
        y0, y1 = y * h // oh, ((y + 1) * h + oh - 1) // oh
        for x in range(ow):
            x0, x1 = x * w // ow, ((x + 1) * w + ow - 1) // ow
            result[:, y, x] = feat[:, y0:y1, x0:x1].mean(axis=(1, 2))
    return result


def clca_boost(feat_deep, feat_shallow, lam):
    b, h, w, c = feat_deep.shape
    shallow = _avgpool_to(feat_shallow, (h, w))
    deep = feat_deep.reshape(b, h * w, c).astype(np.float32)
    shallow = shallow.reshape(b, h * w, shallow.shape[-1])
    corr = np.einsum('bpc,bpd->bcd', deep, shallow, optimize=True) / float(h * w)
    coupling = np.abs(corr).sum(axis=2)
    coupling /= np.maximum(coupling.mean(axis=1, keepdims=True), 1e-12)
    return (1.0 + lam * coupling[:, None, None, :]).astype(np.float32)

def _radial_freq_norm(h, w):
    u = np.arange(h, dtype=np.float64)[:, None] / max(h - 1, 1)
    v = np.arange(w, dtype=np.float64)[None, :] / max(w - 1, 1)
    return np.sqrt(u * u + v * v) / np.sqrt(2.0)

def freq_mask_batch(images, keep_prob, low, high, high_atten=0.2,
                    rng=None, uniform=False):
    rng = np.random if rng is None else rng
    images = np.asarray(images, dtype=np.float32)
    h, w = images.shape[1:3]
    mask = rng.binomial(1, keep_prob, (h, w)).astype(np.float32)
    if not uniform:
        r = _radial_freq_norm(h, w)
        mask[r < low] = 1.0
        mask[r > high] = high_atten
    coeff = dctn(images, axes=(1, 2), norm='ortho')
    return idctn(coeff * mask[None, :, :, None], axes=(1, 2), norm='ortho').astype(np.float32)

def masked_input(images, args, rng):
    if args.mask_mode == 'pixel':
        return images * rng.binomial(1, args.probb, images.shape).astype(np.float32)
    return freq_mask_batch(images, args.probb, args.freq_low, args.freq_high,
                           args.high_atten, rng, uniform=args.mask_mode == 'uniform_dct')

def sim_scale_factor(rng, levels):
    return 0.5 ** rng.randint(levels)

def apply_sim_scale(images, scale):
    return 127.5 + scale * (images - 127.5)

def direction_multiplier(objective):
    return -1.0 if objective == 'cross_entropy' else 1.0

def project_pixels(adv, clean, epsilon):
    return np.clip(adv, np.maximum(clean - epsilon, 0), np.minimum(clean + epsilon, 255))

def _kernel(size, gaussian=False):
    if gaussian:
        x = np.linspace(-3.0, 3.0, size)
        v = np.exp(-0.5 * x * x)
        k = np.outer(v, v)
    else:
        k = np.ones((size, size), np.float32)
        k[size // 2, size // 2] = 0
    return (k / k.sum()).astype(np.float32)[None, :, :, None]

def update_pixels(adv, clean, gradient, momentum, amplification, args):
    gradient = direction_multiplier(args.importance_objective) * gradient
    if args.use_ti:
        gradient = ndimage.convolve(gradient, _kernel(args.Tkern_size, True), mode='constant')
    denom = np.sum(np.abs(gradient), axis=(1, 2, 3), keepdims=True)
    momentum = args.momentum * momentum + gradient / np.maximum(denom, 1e-12)
    if args.use_pi:
        step = args.alpha * args.amplification_factor
        amplification = amplification + step * np.sign(momentum)
        overflow = np.maximum(np.abs(amplification) - args.max_epsilon, 0) * np.sign(amplification)
        projection = args.gamma * step * np.sign(
            ndimage.convolve(overflow, _kernel(args.Pkern_size), mode='constant'))
        amplification = amplification + projection
        adv = adv + step * np.sign(momentum) + projection
    else:
        adv = adv + args.alpha * np.sign(momentum)
    return project_pixels(adv, clean, args.max_epsilon), momentum, amplification

def load_tensorflow():
    import tensorflow as tf
    if not hasattr(tf, 'contrib'):
        raise RuntimeError('This project uses TF-Slim nets with tf.contrib. Use your original '
                           'TensorFlow 1.x environment; TensorFlow 2 compat.v1 alone is insufficient.')
    return tf


def resolve_feature(tf, requested):
    graph = tf.get_default_graph()
    try:
        return graph.get_tensor_by_name(requested if ':' in requested else requested + ':0')
    except KeyError:
        pass
    suffix = requested.split(':')[0]
    matches = [op.outputs[0] for op in graph.get_operations()
               if op.outputs and (op.name == suffix or op.name.endswith('/' + suffix))]
    if len(matches) != 1:
        raise ValueError('Could not uniquely resolve layer %s (%d matches). '
                         'Use layer_names and --layer_config.' % (requested, len(matches)))
    return matches[0]

def prepare_inputs(images, labels):
    clean = np.asarray(images, dtype=np.float32)
    labels = np.asarray(labels, dtype=np.int32)
    if clean.ndim != 4 or clean.shape[-1] != 3:
        raise ValueError('Original utils.load_image requires RGB images, shape B,H,W,3')
    if not len(clean) or len(labels) != len(clean) or np.any((labels < 1) | (labels > 1000)):
        raise ValueError('Expected one ImageNet label in 1..1000 per image')
    if not np.isfinite(clean).all() or clean.min() < 0 or clean.max() > 255:
        raise ValueError('Loader must return finite raw RGB values in [0,255]')
    return clean, labels


def calibrate_sources(sources, batches):
    collected = {s.name: [[] for _ in s.layer_names] for s in sources}
    for images, _, labels in batches:
        clean, labels = prepare_inputs(images, labels)
        for source in sources:
            for store, cv in zip(collected[source.name], source.probe_cv(clean, labels)):
                store.append(cv)
    for source in sources:
        per_image = [np.concatenate(parts) for parts in collected[source.name]]
        source.calibration = calibration_from_scores(per_image)


def save_calibration(path, sources):
    data = {}
    for source in sources:
        data.update(calibration_record(source.name, source.layer_names, source.calibration))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))


def load_calibration(path, sources):
    data = json.loads(Path(path).read_text())
    for source in sources:
        record = data.get(source.name)
        if record is None:
            raise ValueError('Calibration file has no entry for ' + source.name)
        if list(record['layers']) != list(source.layer_names):
            raise ValueError('Calibration layers differ from the candidate pool of ' + source.name)
        if len(record['mean']) != len(source.layer_names) or len(record['std']) != len(source.layer_names):
            raise ValueError('Calibration statistics have the wrong length for ' + source.name)
        source.calibration = {'images': int(record.get('images', 0)),
                              'mean': [float(x) for x in record['mean']],
                              'std': [float(x) for x in record['std']]}


class SourceModel:
    def __init__(self, tf, name, layer_names, args, checkpoint, seed):
        self.tf, self.name, self.args = tf, name, args
        self.calibration = None
        self.grad_scale = 6.0 if name == 'inception_v3' else 1.0
        self.layer_names = list(layer_names)
        self.target = len(layer_names) - 1
        self.native_size = (args.image_size if len(args.models) == 1
                            else utils.image_size[name])
        self.graph = tf.Graph()
        with self.graph.as_default():
            tf.set_random_seed(seed)
            self.raw = tf.placeholder(tf.float32, [None, args.image_size, args.image_size, 3], name='raw_rgb')
            self.labels = tf.placeholder(tf.int32, [None], name='canonical_labels_1_to_1000')
            x = self.raw
            if args.image_size != self.native_size:
                x = tf.image.resize_bilinear(x, [self.native_size, self.native_size], align_corners=False)
            pre = utils.normalization_fn_map[name]
            zero = np.zeros((1, 1, 1, 3), np.float32)
            bias = np.asarray(pre(zero.copy()), dtype=np.float32)
            scale = (np.asarray(pre(np.full_like(zero, 255)), dtype=np.float32) - bias) / 255.0
            if not np.allclose(pre(np.full_like(zero, 127.5)), bias + scale * 127.5, atol=1e-5):
                raise ValueError('Expected affine preprocessing for ' + name)
            x = x * tf.constant(scale) + tf.constant(bias)
            self.di_on = tf.placeholder_with_default(False, [], name='di_on')
            self.di_size = tf.placeholder_with_default(self.native_size, [], name='di_size')
            self.di_top = tf.placeholder_with_default(0, [], name='di_top')
            self.di_left = tf.placeholder_with_default(0, [], name='di_left')
            self.resize_max = args.image_resize or self.native_size + 26
            if self.resize_max <= self.native_size and args.use_di:
                raise ValueError('image_resize must exceed each source model native size')

            def diversify():
                resized = tf.image.resize_nearest_neighbor(x, [self.di_size, self.di_size])
                remain = self.resize_max - self.di_size
                padded = tf.pad(resized, [[0, 0], [self.di_top, remain - self.di_top],
                                          [self.di_left, remain - self.di_left], [0, 0]])
                return tf.image.resize_nearest_neighbor(padded, [self.native_size, self.native_size])

            network_input = tf.cond(self.di_on, diversify, lambda: x)
            network_input.set_shape([None, self.native_size, self.native_size, 3])
            classes = 1000 + utils.offset[name]
            logits, endpoints = utils.nets_factory.get_network_fn(
                name, num_classes=classes, is_training=False)(network_input)
            self.logits = logits
            model_labels = self.labels - (1 - utils.offset[name])
            one_hot = tf.one_hot(model_labels, classes)
            self.true_score = tf.reduce_sum(logits * one_hot)
            self.ce = tf.nn.sparse_softmax_cross_entropy_with_logits(labels=model_labels, logits=logits)
            self.pred = tf.argmax(logits, axis=1, output_type=tf.int32) + (1 - utils.offset[name])
            if args.layer_names:
                for op in self.graph.get_operations():
                    if op.outputs and ('Relu' in op.name or 'concat' in op.name):
                        print(name, op.name, op.outputs[0].shape)
                self.session = None
                return
            inc_features = {}
            if name == 'inception_v3':
                inc_features = {layer: endpoints[layer.split('/')[-2]]
                                for layer in CANDIDATE_LAYERS_BY_MODEL[name]}
            self.feats = [inc_features[layer] if layer in inc_features else resolve_feature(tf, layer)
                          for layer in layer_names]
            for feature in self.feats:
                if feature.shape.ndims != 4 or None in feature.shape.as_list()[1:]:
                    raise ValueError('Candidate must have fixed H,W,C: ' + feature.name)
            self.probe_ops = tf.gradients(self.true_score, self.feats)
            base = tf.reduce_sum(self.ce) if args.importance_objective == 'cross_entropy' else self.true_score
            self.importance_ops = tf.gradients(base, self.feats)
            if any(op is None for op in self.probe_ops + self.importance_ops):
                raise ValueError('A candidate is disconnected from the classification objective')
            self.weight_phs = [tf.placeholder(tf.float32, f.shape, name='weight_%d' % i)
                               for i, f in enumerate(self.feats)]
            self.losses = [tf.reduce_sum(f * w) for f, w in zip(self.feats, self.weight_phs)]
            self.guide_ops = {}
            for deep in range(self.target):
                for shallow in range(deep + 1, self.target + 1):
                    guide = tf.gradients(self.losses[deep], self.feats[shallow])[0]
                    if guide is None:
                        raise ValueError('Invalid depth order / disconnected candidate pair: %s -> %s'
                                         % (layer_names[deep], layer_names[shallow]))
                    self.guide_ops[(deep, shallow)] = guide
            self.input_gradient = tf.gradients(self.losses[self.target], self.raw)[0]
            if self.input_gradient is None:
                raise ValueError('Target feature is disconnected from input')
            saver = tf.train.Saver()
        config = tf.ConfigProto(allow_soft_placement=True)
        config.gpu_options.allow_growth = True
        if args.cpu_threads:
            config.intra_op_parallelism_threads = args.cpu_threads
            config.inter_op_parallelism_threads = args.cpu_threads
        self.session = tf.Session(graph=self.graph, config=config)
        try:
            saver.restore(self.session, checkpoint)
        except Exception:
            self.session.close()
            raise

    def probe_cv(self, clean, labels):
        probe = self.session.run(self.probe_ops, feed_dict={self.raw: clean, self.labels: labels})
        return [image_cv(g) for g in probe]

    def prepare_batch(self, clean, labels, rng):
        n = len(clean)
        feed = {self.raw: clean, self.labels: labels}
        probe = self.session.run(self.probe_ops, feed_dict=feed)
        scores = score_maps(probe, self.args.dls_mode, getattr(self, 'calibration', None))
        del probe
        if self.args.target_only:
            selections = [[self.target] for _ in range(n)]
        elif self.args.use_dynamic_layers:
            selections = select_layers(scores, self.args.topk_layers, n, self.args.dls_mode)
        else:
            selections = [list(range(self.target + 1)) for _ in range(n)]
        groups = group_by_selection(selections)
        union = sorted({i for selected, _ in groups for i in selected})
        clean_features = {}
        if self.args.use_clca and any(len(selected) > 1 for selected, _ in groups):
            values = self.session.run([self.feats[i] for i in union], feed_dict=feed)
            clean_features = dict(zip(union, values))
        weights = {}
        for draw in range(self.args.ens):
            masked = masked_input(clean, self.args, rng)
            if self.args.use_sim:
                masked = apply_sim_scale(masked, sim_scale_factor(rng, self.args.sim_scales))
            values = self.session.run([self.importance_ops[i] for i in union],
                                      feed_dict={self.raw: masked, self.labels: labels})
            for i, value in zip(union, values):
                if not np.isfinite(value).all():
                    raise FloatingPointError('Nonfinite importance gradient in ' + self.name)
                if i not in weights:
                    weights[i] = np.array(value, copy=True)
                else:
                    weights[i] += value
            if self.args.gc_every > 0 and (draw + 1) % self.args.gc_every == 0:
                gc.collect()
        for i in union:
            weights[i] = -normalize(weights[i] / float(self.args.ens), 2)
        plan = []
        for selected, idx in groups:
            group_weights = {i: weights[i][idx] for i in selected}
            if clean_features and len(selected) > 1:
                for deep, shallow in zip(selected[:-1], selected[1:]):
                    group_weights[deep] = group_weights[deep] * clca_boost(
                        clean_features[deep][idx], clean_features[shallow][idx],
                        self.args.clca_lambda)
            plan.append((idx, selected, group_weights))
        return plan, selections, scores

    def attack_gradient(self, adv, plan, rng):
        di_feed = {}
        if self.args.use_di and rng.rand() < self.args.prob:
            size = rng.randint(self.native_size, self.resize_max)
            remain = self.resize_max - size
            di_feed = {self.di_on: True, self.di_size: size,
                       self.di_top: rng.randint(0, remain + 1),
                       self.di_left: rng.randint(0, remain + 1)}
        result = np.zeros(adv.shape, dtype=np.float32)
        for idx, selected, weights in plan:
            feed = {self.raw: adv if len(idx) == len(adv) else adv[idx]}
            feed.update(di_feed)
            effective = weights[selected[0]]
            for deep, shallow in zip(selected[:-1], selected[1:]):
                feed[self.weight_phs[deep]] = effective
                guidance = self.session.run(self.guide_ops[(deep, shallow)], feed_dict=feed)
                effective = normalize(guidance, 2) + weights[shallow]
            feed[self.weight_phs[self.target]] = effective
            part = self.session.run(self.input_gradient, feed_dict=feed)
            if not np.isfinite(part).all():
                raise FloatingPointError('Nonfinite input gradient in ' + self.name)
            result[idx] = part * self.grad_scale
        return result

    def diagnose(self, images, labels):
        ce, pred = self.session.run([self.ce, self.pred],
                                    feed_dict={self.raw: images, self.labels: labels})
        return {'mean_ce': float(np.mean(ce)), 'correct': int(np.sum(pred == labels))}

    def close(self):
        if self.session is not None:
            self.session.close()

def _bool(value):
    if isinstance(value, bool):
        return value
    if value.lower() in ('1', 'true', 'yes'):
        return True
    if value.lower() in ('0', 'false', 'no'):
        return False
    raise argparse.ArgumentTypeError('Expected True or False')

def _ensemble_count(value):
    number = float(value)
    if not np.isfinite(number) or number != int(number) or number < 1:
        raise argparse.ArgumentTypeError('ens must be a positive integer (30.0 is accepted)')
    return int(number)

def checkpoint_for(name, checkpoint_dir='', overrides=None):
    if overrides and name in overrides:
        return overrides[name]
    path = utils.checkpoint_paths.get(name)
    if not path:
        raise ValueError('No checkpoint configured in your utils.py for ' + name)
    if checkpoint_dir:
        return os.path.join(checkpoint_dir, os.path.basename(path))
    return path

def quantize_bounded(images, originals, epsilon):
    lo = np.ceil(np.maximum(0.0, originals - epsilon))
    hi = np.floor(np.minimum(255.0, originals + epsilon))
    if np.any(lo > hi):
        raise ValueError('No integer pixel satisfies the requested bound')
    return np.clip(np.rint(images), lo, hi).astype(np.uint8)

def validate_original_loader_inputs(directory):
    paths = list(Path(directory).iterdir())
    extensions = {'.png', '.jpg', '.bmp'}  
    if not paths:
        raise ValueError('Input directory is empty')
    if any(not p.is_file() or p.suffix.lower() not in extensions or not p.stem.isdigit()
           for p in paths):
        raise ValueError('Original utils loader needs numeric .png/.jpg/.bmp filenames only')
    if len({int(p.stem) for p in paths}) != len(paths):
        raise ValueError('Input stems must be unique')
    labels = getattr(utils, 'ground_truth', None)
    if labels is not None and len(labels) != len(paths):
        raise ValueError('Original utils loaded %d labels for %d images. Check labels.txt order/count '
                         'and its final newline; this script does not alter it.' % (len(labels), len(paths)))

def check_preprocessing(models):
    sample = np.linspace(0, 255, 48, dtype=np.float32).reshape(1, 4, 4, 3)
    for name in models:
        reconstructed = utils.inv_normalization_fn_map[name](
            utils.normalization_fn_map[name](sample.copy()))
        error = float(np.max(np.abs(np.asarray(reconstructed) - sample)))
        if not np.isfinite(error) or error > 1e-3:
            raise ValueError('Preprocessing inverse mismatch for ' + name)
        print('[sanity-check]', name, 'round-trip maximum error:', error)

def normalize_dls_mode(value):
    if value in DLS_MODES or not value.endswith('_zcv'):
        return value
    return ZSCORE_MODE


def normalize_attack_method(value):
    if value.startswith('SAFA'):
        return 'Attack' + value[len('SAFA'):]
    return value


def make_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument('--model_name', default='resnet_v1_152', choices=sorted(CANDIDATE_LAYERS_BY_MODEL))
    p.add_argument('--ensemble_models', default='', help='Comma-separated sources; overrides model_name')
    p.add_argument('--input_dir', default='./dataset/images')
    p.add_argument('--output_dir', default='./adv/SAFA')
    p.add_argument('--checkpoint_dir', default='', help='default')
    p.add_argument('--checkpoint_map', default='', help='JSON mapping model names to checkpoint prefixes')
    p.add_argument('--layer_config', default='', help='JSON mapping each model to deep-to-shallow candidate names; final is target')
    p.add_argument('--max_epsilon', type=float, default=16.0)
    p.add_argument('--num_iter', type=int, default=10)
    p.add_argument('--alpha', type=float, default=None, help='default')
    p.add_argument('--batch_size', type=int, default=20)
    p.add_argument('--momentum', type=float, default=1.0)
    p.add_argument('--image_size', type=int, default=None, help='Shared RGB size (299 for Inception-v3 alone, otherwise 224)')
    p.add_argument('--ens', type=_ensemble_count, default=30, help='Number of masking draws, not source-model count')
    p.add_argument('--probb', type=float, default=0.8)
    p.add_argument('--dls_mode', type=normalize_dls_mode, choices=DLS_MODES, default=ZSCORE_MODE,
                   help='image_zcv (default)')
    p.add_argument('--dls_calibration', default='',
                   help='image_zcv only')
    p.add_argument('--topk_layers', type=int, default=4)
    p.add_argument('--clca_lambda', type=float, default=0.5)
    p.add_argument('--freq_low', type=float, default=0.15)
    p.add_argument('--freq_high', type=float, default=0.60)
    p.add_argument('--high_atten', type=float, default=0.2)
    p.add_argument('--use_sim', type=_bool, nargs='?', const=True, default=True,
                   help='default')
    p.add_argument('--sim_scales', type=int, default=5,
                   help='Number of scale levels')
    p.add_argument('--importance_objective', choices=['cross_entropy', 'true_logit'], default='cross_entropy')
    p.add_argument('--mask_mode', choices=['spectral', 'pixel', 'uniform_dct'], default=None)
    for key, default in [('safa_mode', True), ('use_dynamic_layers', None),
                         ('use_clca', None), ('use_freq_mask', None), ('target_only', False),
                         ('layer_names', False), ('source_diagnostics', True)]:
        p.add_argument('--' + key, type=_bool, nargs='?', const=True, default=default)
    p.add_argument('--attack_method', type=normalize_attack_method, default='AttackPIDI',
                   help='AttackPIDI')
    p.add_argument('--prob', type=float, default=0.7, help='DIM probability')
    p.add_argument('--image_resize', type=int, default=0, help='DIM padded size; 0 uses each native size +26')
    p.add_argument('--amplification_factor', type=float, default=2.5)
    p.add_argument('--gamma', type=float, default=0.5)
    p.add_argument('--Pkern_size', type=int, default=3)
    p.add_argument('--Tkern_size', type=int, default=15)
    p.add_argument('--GPU_ID', default='2', help='Empty string selects CPU')
    p.add_argument('--cpu_threads', type=int, default=0)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--gc_every', type=int, default=1)
    p.add_argument('--debug_sanity_check', type=_bool, nargs='?', const=True, default=True)
    p.add_argument('--log_dir', default='', help='Optional separate directory for config/batch logs')
    p.add_argument('--layer_name', default='', help='Optional target within the configured candidate pool')
    p.add_argument('--layer_num', type=int, default=None, help='Legacy flag: use topk_layers instead')
    return p

def resolve_args(args):
    args.models = [s.strip() for s in (args.ensemble_models or args.model_name).split(',') if s.strip()]
    if not args.models or set(args.models) - set(CANDIDATE_LAYERS_BY_MODEL):
        raise ValueError('Select sources from ' + ', '.join(sorted(CANDIDATE_LAYERS_BY_MODEL)))
    if len(set(args.models)) != len(args.models):
        raise ValueError('Duplicate source models are not allowed')
    if args.image_size is None:
        args.image_size = utils.image_size['inception_v3'] if args.models == ['inception_v3'] else 224
    pools = dict(CANDIDATE_LAYERS_BY_MODEL)
    if args.layer_config:
        with open(args.layer_config) as f:
            custom = json.load(f)
            if not isinstance(custom, dict) or set(custom) - set(pools):
                raise ValueError('Custom layers can only override supported source models')
            pools.update(custom)
    for name in args.models:
        if name not in pools or name not in utils.offset:
            raise ValueError('Unsupported source model: ' + name)
        if not isinstance(pools[name], list) or not pools[name] or len(set(pools[name])) != len(pools[name]):
            raise ValueError('Candidate pool must be a nonempty list of unique layer names')
    if args.layer_name:
        if len(args.models) != 1:
            raise ValueError('Use layer_config for model-specific ensemble targets')
        name = args.models[0]
        if args.layer_name not in pools[name]:
            raise ValueError('Target is outside the configured pool; provide its complete pool with --layer_config')
        pools[name] = pools[name][:pools[name].index(args.layer_name) + 1]
    if args.layer_num is not None:
        print('NOTE: legacy layer_num does not control DLS; topk_layers controls total K.')
    args.use_dynamic_layers = args.safa_mode if args.use_dynamic_layers is None else args.use_dynamic_layers
    args.use_clca = args.safa_mode if args.use_clca is None else args.use_clca
    if args.mask_mode is None:
        spectral = args.safa_mode if args.use_freq_mask is None else args.use_freq_mask
        args.mask_mode = 'spectral' if spectral else 'pixel'
    elif args.use_freq_mask is not None and (args.mask_mode != 'pixel') != args.use_freq_mask:
        raise ValueError('Conflicting mask_mode and use_freq_mask')
    if args.num_iter < 1 or args.ens < 1 or args.batch_size < 1:
        raise ValueError('num_iter, ens and batch_size must be positive')
    if args.max_epsilon < 0 or args.momentum < 0 or args.clca_lambda < 0:
        raise ValueError('epsilon, momentum and clca_lambda must be nonnegative')
    args.alpha = args.max_epsilon / args.num_iter if args.alpha is None else args.alpha
    if args.alpha < 0:
        raise ValueError('alpha must be nonnegative')
    if not 0 < args.freq_low < args.freq_high < 1:
        raise ValueError('Require 0 < freq_low < freq_high < 1')
    if not all(0 <= p <= 1 for p in [args.probb, args.high_atten, args.prob]):
        raise ValueError('Probabilities and attenuation must be in [0,1]')
    if args.use_dynamic_layers and not args.target_only:
        for name in args.models:
            if not 1 <= args.topk_layers <= len(pools[name]):
                raise ValueError('K exceeds pool size for ' + name + '; set topk_layers explicitly')
    if args.image_size < 1:
        raise ValueError('image_size must be positive')
    if not args.attack_method.startswith('Attack'):
        raise ValueError('Use Attack (optionally DI, PI, TI); unrelated baseline attacks are not implemented here')
    suffix = args.attack_method[len('Attack'):]
    for tag in ('DI', 'PI', 'TI'):
        setattr(args, 'use_' + tag.lower(), tag in suffix)
    if suffix.replace('DI', '').replace('PI', '').replace('TI', ''):
        raise ValueError('Unknown attack_method suffix: ' + suffix)
    for size in (args.Pkern_size, args.Tkern_size):
        if size < 3 or size % 2 == 0:
            raise ValueError('Kernel sizes must be odd and >=3')
    if args.amplification_factor <= 0 or args.gamma < 0:
        raise ValueError('Invalid PIM parameters')
    return pools

def main(argv=None):
    args = make_parser().parse_args(argv)
    os.environ['CUDA_VISIBLE_DEVICES'] = args.GPU_ID
    global utils
    utils = importlib.import_module('utils')
    pools = resolve_args(args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf = load_tensorflow()
    overrides = {}
    if args.checkpoint_map:
        with open(args.checkpoint_map) as f:
            overrides = json.load(f)
    output = Path(args.output_dir)
    log = None
    if not args.layer_names:
        if output.exists() and any(output.iterdir()):
            raise ValueError('Output directory is not empty; choose a new output_dir')
        validate_original_loader_inputs(args.input_dir)
        if args.debug_sanity_check:
            check_preprocessing(args.models)
        output.mkdir(parents=True, exist_ok=True)
        if args.log_dir:
            log_dir = Path(args.log_dir)
            if output.resolve() == log_dir.resolve() or output.resolve() in log_dir.resolve().parents:
                raise ValueError('Keep log_dir outside output_dir for compatibility with your evaluator')
            if log_dir.exists() and any(log_dir.iterdir()):
                raise ValueError('Log directory must be empty')
            log_dir.mkdir(parents=True, exist_ok=True)
            with open(str(log_dir / 'run_config.json'), 'w') as f:
                json.dump(dict(vars(args), candidate_layers={m: pools[m] for m in args.models}), f, indent=2)
            log = open(str(log_dir / 'batch_log.jsonl'), 'w')
    sources = []
    try:
        for index, name in enumerate(args.models):
            sources.append(SourceModel(tf, name, pools[name], args,
                                       checkpoint_for(name, args.checkpoint_dir, overrides),
                                       args.seed + index))
        if args.layer_names:
            return
        calibration_seconds = 0.0
        if args.dls_mode == ZSCORE_MODE and args.use_dynamic_layers and not args.target_only:
            cal_path = (Path(args.dls_calibration) if args.dls_calibration else
                        Path(args.log_dir) / 'dls_calibration.json' if args.log_dir else None)
            if cal_path is not None and cal_path.exists():
                load_calibration(cal_path, sources)
                print('Loaded DLS calibration from', cal_path)
            else:
                print('Calibrating image_zcv (probe-only pass over all images)...', flush=True)
                calibration_start = time.perf_counter()
                calibrate_sources(sources, utils.load_image(os.path.join(args.input_dir, ''),
                                                            args.image_size, args.batch_size))
                calibration_seconds = time.perf_counter() - calibration_start
                if cal_path is not None:
                    save_calibration(cal_path, sources)
                    print('Saved DLS calibration to', cal_path)
            for source in sources:
                print('DLS calibration', source.name, 'CV mean', np.round(source.calibration['mean'], 3),
                      'std', np.round(source.calibration['std'], 3))
        mask_rngs = [np.random.RandomState(args.seed + 1009 * i) for i in range(len(sources))]
        di_rngs = [np.random.RandomState(args.seed + 100000 + 1009 * i) for i in range(len(sources))]
        print('SAFA models:', args.models)
        total = 0
        total_seconds = 0.0
        gradient_calls = batch_count = 0
        batches = utils.load_image(os.path.join(args.input_dir, ''), args.image_size, args.batch_size)
        for batch_id, (images, names, labels) in enumerate(batches):
            clean, labels = prepare_inputs(images, labels)
            states, records = [], []
            for source, rng in zip(sources, mask_rngs):
                start = time.perf_counter()
                plan, selections, cvs = source.prepare_batch(clean, labels, rng)
                total_seconds += time.perf_counter() - start
                gradient_calls += 1 + args.ens + args.num_iter * sum(
                    len(selected) for _, selected, _ in plan)
                states.append(plan)
                record = {'model': source.name, 'dls_mode': args.dls_mode,
                          'cv': [np.asarray(c).tolist() for c in cvs],
                          'selection_groups': [
                              {'images': idx.tolist(), 'selected_indices': selected,
                               'selected_layers': [source.layer_names[i] for i in selected]}
                              for idx, selected, _ in plan]}
                if len(plan) == 1:
                    record['selected_indices'] = plan[0][1]
                    record['selected_layers'] = record['selection_groups'][0]['selected_layers']
                if args.source_diagnostics:
                    record['clean'] = source.diagnose(clean, labels)
                records.append(record)
            start = time.perf_counter()
            adv = clean.copy()
            momentum = np.zeros_like(clean)
            amplification = np.zeros_like(clean)
            for _ in range(args.num_iter):
                gradient = np.zeros_like(clean)
                for source, plan, rng in zip(sources, states, di_rngs):
                    gradient += source.attack_gradient(adv, plan, rng)
                adv, momentum, amplification = update_pixels(
                    adv, clean, gradient, momentum, amplification, args)
            saved = quantize_bounded(adv, clean, args.max_epsilon)
            total_seconds += time.perf_counter() - start
            batch_count += 1
            distances = np.max(np.abs(saved.astype(np.float32) - clean), axis=(1, 2, 3))
            if not np.isfinite(adv).all() or np.any(distances > args.max_epsilon + 1e-6):
                raise AssertionError('Output violates finite-value / perturbation constraints')

            if len(saved) != len(names):
              raise ValueError("Image count and filename count do not match")

            for image, original_name in zip(saved, names):
              filename = Path(str(original_name)).stem + ".png"
              save_path = output / filename
              Image.fromarray(image).save(str(save_path), format="PNG")
            print("Images saved in:", output.resolve())
            for source, record in zip(sources, records):
                if args.source_diagnostics:
                    record['adversarial'] = source.diagnose(saved.astype(np.float32), labels)
            if log is not None:
                log.write(json.dumps({'batch': batch_id, 'names': [str(n) for n in names],
                                      'models': records, 'max_linf': float(distances.max())}) + '\n')
                log.flush()
            total += len(clean)
            print('Generated %d images; batch %d selections (subset: images): %s; max L_inf %.3f' %
                  (total, batch_id,
                   {r['model']: {str(g['selected_indices']): len(g['images'])
                                 for g in r['selection_groups']} for r in records},
                   float(distances.max())))
        if total:
            report = (Path(args.log_dir) / 'efficiency_results.txt' if args.log_dir else
                      output.with_name(output.name + '_efficiency_results.txt'))
            line = ('method={} | model={} | images={} | batch_size={} | '
                    'gradient_calls_per_batch={:.6f} | seconds_per_image={:.6f} | '
                    'dls_mode={} | calibration_seconds={:.6f}'.format(
                        args.attack_method, ','.join(args.models), total, args.batch_size,
                        gradient_calls / batch_count, total_seconds / total,
                        args.dls_mode, calibration_seconds))
            with report.open('a', encoding='utf-8') as results:
                print(line, file=results)
            print('Efficiency:', report.resolve())
        print('Done. Images:', str(output))
    finally:
        for source in sources:
            source.close()
        if log is not None:
            log.close()

if __name__ == '__main__':
    main()