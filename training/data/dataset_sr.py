import os
import random
import re
import cv2
import numpy as np
import torch.utils.data as data
import training.utils.utils_image as util


def _is_lmdb_path(path):
    return isinstance(path, str) and path.endswith('.lmdb')


def _parse_lmdb_shape(line):
    match = re.search(r'\((\d+)\s*,\s*(\d+)\s*,\s*(\d+)\)', line)
    if match is None:
        return None
    return tuple(int(x) for x in match.groups())


def _read_lmdb_entries(lmdb_path):
    meta_info_path = os.path.join(lmdb_path, 'meta_info.txt')
    assert os.path.isfile(meta_info_path), 'Error: LMDB meta_info.txt is missing: {}'.format(meta_info_path)

    keys = []
    paths = []
    shapes = []
    with open(meta_info_path, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            filename = line.split()[0]
            keys.append(os.path.splitext(filename)[0])
            paths.append(os.path.join(lmdb_path, filename))
            shapes.append(_parse_lmdb_shape(line))

    assert keys, 'Error: LMDB meta_info.txt is empty: {}'.format(meta_info_path)
    return keys, paths, shapes


def _read_lmdb_keys(lmdb_path):
    keys, paths, _ = _read_lmdb_entries(lmdb_path)
    return keys, paths


def _decode_lmdb_img(img_bytes, n_channels=3):
    img_np = np.frombuffer(img_bytes, np.uint8)

    if n_channels == 1:
        img = cv2.imdecode(img_np, cv2.IMREAD_GRAYSCALE)
        assert img is not None, 'Error: failed to decode image bytes from LMDB.'
        img = np.expand_dims(img, axis=2)
    elif n_channels == 3:
        img = cv2.imdecode(img_np, cv2.IMREAD_UNCHANGED)
        assert img is not None, 'Error: failed to decode image bytes from LMDB.'
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGB)
        elif img.shape[2] == 4:
            img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGB)
        else:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError('Unsupported n_channels: {}'.format(n_channels))

    return img


class DatasetSR(data.Dataset):


    def __init__(self, opt):
        super(DatasetSR, self).__init__()
        self.opt = opt
        self.n_channels = opt['n_channels'] if opt['n_channels'] else 3
        self.sf = opt['scale'] if opt['scale'] else 4
        self.patch_size = self.opt['H_size'] if self.opt['H_size'] else 96
        self.L_size = self.patch_size // self.sf
        self.use_augmentation = opt.get('use_augmentation', opt.get('use_augment', True))
        io_backend = opt.get('io_backend') or {}
        self.io_backend_type = str(io_backend.get('type') or '').lower()
        self.is_lmdb = self.io_backend_type == 'lmdb' or _is_lmdb_path(opt['dataroot_H'])
        self.env_H = None
        self.env_L = None
        self.cache_decoded_images = bool(opt.get('cache_decoded_images', False))
        self.cache_H = None
        self.cache_L = None


        if self.is_lmdb:
            self.keys_H, self.paths_H, self.shapes_H = _read_lmdb_entries(opt['dataroot_H'])
            if opt['dataroot_L']:
                assert _is_lmdb_path(opt['dataroot_L']), 'Error: dataroot_L should be an LMDB path.'
                self.keys_L, self.paths_L, self.shapes_L = _read_lmdb_entries(opt['dataroot_L'])
            else:
                self.keys_L, self.paths_L, self.shapes_L = None, None, None
        else:
            self.keys_H, self.keys_L = None, None
            self.shapes_H, self.shapes_L = None, None
            self.paths_H = util.get_image_paths(opt['dataroot_H'])
            self.paths_L = util.get_image_paths(opt['dataroot_L'])

        assert self.paths_H, 'Error: H path is empty.'
        if self.paths_L and self.paths_H:
            assert len(self.paths_L) == len(self.paths_H), 'L/H mismatch - {}, {}.'.format(len(self.paths_L), len(self.paths_H))

        if self.is_lmdb and self.paths_L and self.opt['phase'] == 'train':
            self._filter_train_pairs_by_size()

        if self.cache_decoded_images:
            self.cache_H = [None] * len(self.paths_H)
            self.cache_L = [None] * len(self.paths_L) if self.paths_L else None

    def _filter_train_pairs_by_size(self):
        keep = []
        for i, (shape_H, shape_L) in enumerate(zip(self.shapes_H, self.shapes_L)):
            if shape_H is None or shape_L is None:
                keep.append(i)
                continue
            h_H, w_H = shape_H[:2]
            h_L, w_L = shape_L[:2]
            h_H = (h_H // self.sf) * self.sf
            w_H = (w_H // self.sf) * self.sf
            if h_H >= self.patch_size and w_H >= self.patch_size and h_L >= self.L_size and w_L >= self.L_size:
                keep.append(i)

        before = len(self.paths_H)
        assert keep, 'Error: no LMDB samples are large enough for H_size={} scale={}'.format(self.patch_size, self.sf)
        if len(keep) != before:
            self.keys_H = [self.keys_H[i] for i in keep]
            self.paths_H = [self.paths_H[i] for i in keep]
            self.shapes_H = [self.shapes_H[i] for i in keep]
            self.keys_L = [self.keys_L[i] for i in keep]
            self.paths_L = [self.paths_L[i] for i in keep]
            self.shapes_L = [self.shapes_L[i] for i in keep]
            print('DatasetSR: kept {}/{} LMDB pairs with HR >= {} and LR >= {}.'.format(
                len(keep), before, self.patch_size, self.L_size))

    def _ensure_lmdb_open(self):
        if self.env_H is None:
            try:
                import lmdb
            except ImportError:
                raise ImportError('Please install lmdb to train DatasetSR from LMDB.')
            self.env_H = lmdb.open(self.opt['dataroot_H'], readonly=True, lock=False, readahead=False, meminit=False)
            if self.keys_L:
                self.env_L = lmdb.open(self.opt['dataroot_L'], readonly=True, lock=False, readahead=False, meminit=False)

    def _read_lmdb_img(self, env, key, lmdb_path):
        with env.begin(write=False) as txn:
            img_bytes = txn.get(key.encode('ascii'))
        assert img_bytes is not None, 'Error: key {} not found in LMDB {}'.format(key, lmdb_path)
        return _decode_lmdb_img(img_bytes, self.n_channels)

    def _read_H(self, index):
        H_path = self.paths_H[index]
        if self.cache_H is not None and self.cache_H[index] is not None:
            return H_path, self.cache_H[index]
        if self.is_lmdb:
            self._ensure_lmdb_open()
            img_H = self._read_lmdb_img(self.env_H, self.keys_H[index], self.opt['dataroot_H'])
        else:
            img_H = util.imread_uint(H_path, self.n_channels)
        if self.cache_H is not None:
            self.cache_H[index] = img_H
        return H_path, img_H

    def _read_L(self, index):
        L_path = self.paths_L[index]
        if self.cache_L is not None and self.cache_L[index] is not None:
            return L_path, self.cache_L[index]
        if self.is_lmdb:
            self._ensure_lmdb_open()
            img_L = self._read_lmdb_img(self.env_L, self.keys_L[index], self.opt['dataroot_L'])
        else:
            img_L = util.imread_uint(L_path, self.n_channels)
        if self.cache_L is not None:
            self.cache_L[index] = img_L
        return L_path, img_L

    def __getstate__(self):
        state = self.__dict__.copy()
        state['env_H'] = None
        state['env_L'] = None
        return state

    def __getitem__(self, index):

        L_path = None


        H_path, img_H = self._read_H(index)
        img_H = util.uint2single(img_H)


        img_H = util.modcrop(img_H, self.sf)


        if self.paths_L:


            L_path, img_L = self._read_L(index)
            img_L = util.uint2single(img_L)

        else:


            H, W = img_H.shape[:2]
            img_L = util.imresize_np(img_H, 1 / self.sf, True)


        if self.opt['phase'] == 'train':

            H, W, C = img_L.shape


            rnd_h = random.randint(0, max(0, H - self.L_size))
            rnd_w = random.randint(0, max(0, W - self.L_size))
            img_L = img_L[rnd_h:rnd_h + self.L_size, rnd_w:rnd_w + self.L_size, :]


            rnd_h_H, rnd_w_H = int(rnd_h * self.sf), int(rnd_w * self.sf)
            img_H = img_H[rnd_h_H:rnd_h_H + self.patch_size, rnd_w_H:rnd_w_H + self.patch_size, :]


            if self.use_augmentation:
                mode = random.randint(0, 7)
                img_L, img_H = util.augment_img(img_L, mode=mode), util.augment_img(img_H, mode=mode)


        img_H, img_L = util.single2tensor3(img_H), util.single2tensor3(img_L)

        if L_path is None:
            L_path = H_path

        return {'L': img_L, 'H': img_H, 'L_path': L_path, 'H_path': H_path}

    def __len__(self):
        return len(self.paths_H)
