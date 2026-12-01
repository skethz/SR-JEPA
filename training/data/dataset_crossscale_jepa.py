"""Aligned x2/x3/x4 LMDB crops for cross-scale JEPA pretraining.

The batch sampler passes ``(image_index, scale)`` tuples to this dataset.  Every
sample in a batch therefore uses the same scale, while a single DataLoader can
alternate scales without opening three independent worker pools.
"""

import os
import random

import torch.utils.data as data

import training.utils.utils_image as util
from training.data.dataset_sr import _decode_lmdb_img, _is_lmdb_path, _read_lmdb_entries


class DatasetCrossScaleJEPA(data.Dataset):
    """Return an LR32 crop and its aligned HR crop at a requested scale."""

    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.n_channels = int(opt.get('n_channels') or 3)
        self.scales = tuple(int(scale) for scale in (opt.get('scales') or (2, 3, 4)))
        self.lr_size = int(opt.get('L_size') or opt.get('LR_size') or 32)
        self.use_augmentation = bool(
            opt.get('use_augmentation', opt.get('use_augment', False)))
        self.exclude_key_prefixes = tuple(
            str(prefix).replace('\\', '/').lstrip('./')
            for prefix in (opt.get('exclude_key_prefixes') or ()))

        if not self.scales:
            raise ValueError('DatasetCrossScaleJEPA requires at least one scale')
        if len(set(self.scales)) != len(self.scales):
            raise ValueError('scales must be unique, got {}'.format(self.scales))
        if any(scale < 2 for scale in self.scales):
            raise ValueError('cross-scale JEPA scales must be >= 2, got {}'.format(self.scales))
        if self.lr_size < 1:
            raise ValueError('LR_size must be positive, got {}'.format(self.lr_size))

        self.lmdb_path_H = opt.get('dataroot_H')
        if not _is_lmdb_path(self.lmdb_path_H):
            raise ValueError('dataroot_H must be an LMDB path, got {}'.format(self.lmdb_path_H))

        self.keys_H, self.paths_H, self.shapes_H = _read_lmdb_entries(self.lmdb_path_H)
        self.lmdb_paths_L = {}
        self.keys_L = {}
        self.paths_L = {}
        self.shapes_L = {}

        for scale in self.scales:
            key = 'dataroot_L_X{}'.format(scale)
            lmdb_path = opt.get(key)
            if not _is_lmdb_path(lmdb_path):
                raise ValueError('{} must be an LMDB path, got {}'.format(key, lmdb_path))
            keys, paths, shapes = _read_lmdb_entries(lmdb_path)
            if keys != self.keys_H:
                raise ValueError(
                    'LMDB key mismatch between HR and x{}: {} versus {} entries'.format(
                        scale, len(self.keys_H), len(keys)))
            self.lmdb_paths_L[scale] = lmdb_path
            self.keys_L[scale] = keys
            self.paths_L[scale] = paths
            self.shapes_L[scale] = shapes

        self._filter_entries()
        self.env_H = None
        self.env_L = {scale: None for scale in self.scales}

    def _filter_entries(self):
        keep = []
        excluded_by_prefix = 0
        excluded_by_size = 0

        for index, key in enumerate(self.keys_H):
            normalized_key = key.replace('\\', '/').lstrip('./')
            if self.exclude_key_prefixes and any(
                    normalized_key.startswith(prefix)
                    for prefix in self.exclude_key_prefixes):
                excluded_by_prefix += 1
                continue

            shape_H = self.shapes_H[index]
            large_enough = True
            for scale in self.scales:
                shape_L = self.shapes_L[scale][index]
                if shape_H is None or shape_L is None:
                    continue
                h_H, w_H = shape_H[:2]
                h_L, w_L = shape_L[:2]
                h_H = (h_H // scale) * scale
                w_H = (w_H // scale) * scale
                if (h_H < self.lr_size * scale or
                        w_H < self.lr_size * scale or
                        h_L < self.lr_size or w_L < self.lr_size):
                    large_enough = False
                    break

            if not large_enough:
                excluded_by_size += 1
                continue
            keep.append(index)

        if not keep:
            raise ValueError(
                'No aligned LMDB samples remain for LR_size={} and scales={}'.format(
                    self.lr_size, self.scales))

        before = len(self.keys_H)
        self.keys_H = [self.keys_H[index] for index in keep]
        self.paths_H = [self.paths_H[index] for index in keep]
        self.shapes_H = [self.shapes_H[index] for index in keep]
        for scale in self.scales:
            self.keys_L[scale] = [self.keys_L[scale][index] for index in keep]
            self.paths_L[scale] = [self.paths_L[scale][index] for index in keep]
            self.shapes_L[scale] = [self.shapes_L[scale][index] for index in keep]

        print(
            'DatasetCrossScaleJEPA: kept {}/{} aligned samples; excluded {} by prefix '
            'and {} by LR{} size for scales {}.'.format(
                len(keep), before, excluded_by_prefix, excluded_by_size,
                self.lr_size, self.scales))

    def _ensure_lmdb_open(self):
        if self.env_H is not None:
            return
        try:
            import lmdb
        except ImportError as error:
            raise ImportError('Please install lmdb for cross-scale JEPA pretraining.') from error

        self.env_H = lmdb.open(
            self.lmdb_path_H, readonly=True, lock=False,
            readahead=False, meminit=False)
        for scale in self.scales:
            self.env_L[scale] = lmdb.open(
                self.lmdb_paths_L[scale], readonly=True, lock=False,
                readahead=False, meminit=False)

    @staticmethod
    def _read_lmdb_img(env, key, lmdb_path, n_channels):
        with env.begin(write=False) as transaction:
            image_bytes = transaction.get(key.encode('ascii'))
        if image_bytes is None:
            raise KeyError('Key {} is missing from {}'.format(key, lmdb_path))
        return _decode_lmdb_img(image_bytes, n_channels)

    def __getstate__(self):
        state = self.__dict__.copy()
        state['env_H'] = None
        state['env_L'] = {scale: None for scale in self.scales}
        return state

    def __getitem__(self, request):
        if not isinstance(request, (tuple, list)) or len(request) != 2:
            raise TypeError(
                'DatasetCrossScaleJEPA expects an (index, scale) request, got {!r}'.format(
                    request))
        index, scale = int(request[0]), int(request[1])
        if scale not in self.scales:
            raise ValueError('Requested scale {} is not in {}'.format(scale, self.scales))

        self._ensure_lmdb_open()
        key_H = self.keys_H[index]
        key_L = self.keys_L[scale][index]
        image_H = self._read_lmdb_img(
            self.env_H, key_H, self.lmdb_path_H, self.n_channels)
        image_L = self._read_lmdb_img(
            self.env_L[scale], key_L, self.lmdb_paths_L[scale], self.n_channels)

        image_H = util.uint2single(image_H)
        image_L = util.uint2single(image_L)
        image_H = util.modcrop(image_H, scale)

        aligned_h = min(image_L.shape[0], image_H.shape[0] // scale)
        aligned_w = min(image_L.shape[1], image_H.shape[1] // scale)
        if aligned_h < self.lr_size or aligned_w < self.lr_size:
            raise RuntimeError(
                'Sample {} is too small at x{} after decode: LR {}x{}, HR {}x{}'.format(
                    key_H, scale, image_L.shape[0], image_L.shape[1],
                    image_H.shape[0], image_H.shape[1]))

        top = random.randint(0, aligned_h - self.lr_size)
        left = random.randint(0, aligned_w - self.lr_size)
        image_L = image_L[
            top:top + self.lr_size,
            left:left + self.lr_size,
            :]

        hr_size = self.lr_size * scale
        top_H, left_H = top * scale, left * scale
        image_H = image_H[
            top_H:top_H + hr_size,
            left_H:left_H + hr_size,
            :]

        if self.use_augmentation:
            mode = random.randint(0, 7)
            image_L = util.augment_img(image_L, mode=mode)
            image_H = util.augment_img(image_H, mode=mode)

        image_H = util.single2tensor3(image_H)
        image_L = util.single2tensor3(image_L)
        return {
            'L': image_L,
            'H': image_H,
            'scale': scale,
            'L_path': self.paths_L[scale][index],
            'H_path': self.paths_H[index],
        }

    def __len__(self):
        return len(self.paths_H)
