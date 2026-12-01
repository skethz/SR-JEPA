"""Scale-balanced pixel crops plus same-region x2/x3/x4 JEPA crops.

Normal requests use the proven fixed LR crop size (LR64 by default), producing
HR128/192/256 for x2/x3/x4.  Aligned-JEPA requests instead select one canonical
HR crop whose top/left coordinates are divisible by lcm(2,3,4), so the x2/x3/x4
views address exactly the same source pixels.
"""

import math
import random

import training.utils.utils_image as util
from training.data.dataset_crossscale_jepa import DatasetCrossScaleJEPA


class DatasetMultiScaleSRJEPA(DatasetCrossScaleJEPA):
    """Return a deterministic crop requested by the multi-scale batch sampler.

    Requests are ``(index, scale, aligned_jepa, crop_seed)``.  A deterministic
    crop seed makes resume/replay exact even with persistent multi-worker loading.
    """

    def __init__(self, opt):
        super().__init__(opt)
        self.aligned_hr_size = int(opt.get("aligned_H_size", 192))
        self.scale_lcm = 1
        for scale in self.scales:
            self.scale_lcm = math.lcm(self.scale_lcm, int(scale))
        if self.aligned_hr_size < 1:
            raise ValueError("aligned_H_size must be positive")
        if self.aligned_hr_size % self.scale_lcm:
            raise ValueError(
                "aligned_H_size={} must be divisible by lcm(scales)={}".format(
                    self.aligned_hr_size, self.scale_lcm))

    def _common_hr_extent(self, index, image_H):
        common_h, common_w = image_H.shape[:2]
        for scale in self.scales:
            shape = self.shapes_L[scale][index]
            if shape is None:
                continue
            common_h = min(common_h, int(shape[0]) * scale)
            common_w = min(common_w, int(shape[1]) * scale)
        return common_h, common_w

    def __getitem__(self, request):
        if not isinstance(request, (tuple, list)) or len(request) != 4:
            raise TypeError(
                "DatasetMultiScaleSRJEPA expects "
                "(index, scale, aligned_jepa, crop_seed), got {!r}".format(
                    request))
        index = int(request[0])
        scale = int(request[1])
        aligned_jepa = bool(request[2])
        crop_seed = int(request[3])
        if scale not in self.scales:
            raise ValueError(
                "Requested scale {} is not in {}".format(scale, self.scales))

        self._ensure_lmdb_open()
        key_H = self.keys_H[index]
        key_L = self.keys_L[scale][index]
        image_H = self._read_lmdb_img(
            self.env_H, key_H, self.lmdb_path_H, self.n_channels)
        image_L = self._read_lmdb_img(
            self.env_L[scale], key_L, self.lmdb_paths_L[scale],
            self.n_channels)
        image_H = util.uint2single(image_H)
        image_L = util.uint2single(image_L)

        rng = random.Random(crop_seed)
        if aligned_jepa:
            common_h, common_w = self._common_hr_extent(index, image_H)
            if (common_h < self.aligned_hr_size or
                    common_w < self.aligned_hr_size):
                raise RuntimeError(
                    "Sample {} is too small for aligned HR{} crop: {}x{}".format(
                        key_H, self.aligned_hr_size, common_h, common_w))
            max_top_units = (
                common_h - self.aligned_hr_size) // self.scale_lcm
            max_left_units = (
                common_w - self.aligned_hr_size) // self.scale_lcm
            top_H = rng.randint(0, max_top_units) * self.scale_lcm
            left_H = rng.randint(0, max_left_units) * self.scale_lcm
            hr_size = self.aligned_hr_size
            lr_size = hr_size // scale
            top, left = top_H // scale, left_H // scale
        else:
            aligned_h = min(image_L.shape[0], image_H.shape[0] // scale)
            aligned_w = min(image_L.shape[1], image_H.shape[1] // scale)
            if aligned_h < self.lr_size or aligned_w < self.lr_size:
                raise RuntimeError(
                    "Sample {} is too small at x{} after decode: "
                    "LR {}x{}, HR {}x{}".format(
                        key_H, scale, image_L.shape[0], image_L.shape[1],
                        image_H.shape[0], image_H.shape[1]))
            lr_size = self.lr_size
            top = rng.randint(0, aligned_h - lr_size)
            left = rng.randint(0, aligned_w - lr_size)
            hr_size = lr_size * scale
            top_H, left_H = top * scale, left * scale

        image_L = image_L[
            top:top + lr_size,
            left:left + lr_size,
            :]
        image_H = image_H[
            top_H:top_H + hr_size,
            left_H:left_H + hr_size,
            :]
        if (image_L.shape[0] != lr_size or image_L.shape[1] != lr_size or
                image_H.shape[0] != hr_size or image_H.shape[1] != hr_size):
            raise RuntimeError(
                "Aligned crop failed for {} x{}: LR {} HR {}".format(
                    key_H, scale, image_L.shape, image_H.shape))

        if self.use_augmentation:
            mode = rng.randint(0, 7)
            image_L = util.augment_img(image_L, mode=mode)
            image_H = util.augment_img(image_H, mode=mode)

        return {
            "L": util.single2tensor3(image_L),
            "H": util.single2tensor3(image_H),
            "scale": scale,
            "aligned_jepa": int(aligned_jepa),
            "crop_seed": crop_seed,
            "L_path": self.paths_L[scale][index],
            "H_path": self.paths_H[index],
        }
