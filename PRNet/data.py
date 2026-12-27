from PIL import Image
import torch.utils.data as data
import torch
import random
import numpy as np
from PIL import ImageEnhance


def cv_random_flip(*items):
    flip_flag = random.randint(0, 1)
    if flip_flag == 1:
        items = tuple(item.transpose(Image.FLIP_LEFT_RIGHT) for item in items)
    return items


def randomCrop(*items):
    border = 30
    image = items[0]
    image_width = image.size[0]
    image_height = image.size[1]
    crop_win_width = np.random.randint(image_width - border, image_width)
    crop_win_height = np.random.randint(image_height - border, image_height)
    random_region = (
        (image_width - crop_win_width) >> 1,
        (image_height - crop_win_height) >> 1,
        (image_width + crop_win_width) >> 1,
        (image_height + crop_win_height) >> 1,
    )
    return tuple(item.crop(random_region) for item in items)


def randomRotation(*items):
    mode = Image.BICUBIC
    if random.random() > 0.8:
        random_angle = np.random.randint(-15, 15)
        items = tuple(item.rotate(random_angle, mode) for item in items)
    return items


def colorEnhance(image):
    bright_intensity = random.randint(5, 15) / 10.0
    image = ImageEnhance.Brightness(image).enhance(bright_intensity)
    contrast_intensity = random.randint(5, 15) / 10.0
    image = ImageEnhance.Contrast(image).enhance(contrast_intensity)
    color_intensity = random.randint(0, 20) / 10.0
    image = ImageEnhance.Color(image).enhance(color_intensity)
    sharp_intensity = random.randint(0, 30) / 10.0
    image = ImageEnhance.Sharpness(image).enhance(sharp_intensity)
    return image


def randomPeper(img):
    img = np.array(img)
    noiseNum = int(0.0015 * img.shape[0] * img.shape[1])
    for i in range(noiseNum):
        randX = random.randint(0, img.shape[0] - 1)

        randY = random.randint(0, img.shape[1] - 1)

        if random.randint(0, 1) == 0:
            img[randX, randY] = 0

        else:
            img[randX, randY] = 255
    return Image.fromarray(img)


def index_images(folder):
    images = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".bmp"):
            continue
        if path.stem in images:
            raise ValueError(f"Duplicate filename stem in {folder}: {path.stem}")
        images[path.stem] = path
    if not images:
        raise ValueError(f"No images in {folder}")
    return images


def transform(image):
    resized = image.resize((384, 384), Image.Resampling.BILINEAR)
    pixels = torch.from_numpy(np.array(resized))
    if pixels.ndim == 2:
        pixels = pixels.unsqueeze(-1)
    return pixels.permute(2, 0, 1).contiguous().float().div_(255)


class RGBD(data.Dataset):
    def __init__(self, root, training=False):
        self.training = training
        dirs = ["RGB", "depth", "depth_pseudo"]
        if training or (root / "GT").is_dir():
            dirs.append("GT")
        files = [index_images(root / d) for d in dirs]
        for d, f in zip(dirs, files):
            if f.keys() != files[0].keys():
                raise ValueError(f"Unmatched filenames in {root/d}")
        self.samples = [[f[k] for f in files] for k in files[0]]
        self.mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        paths = self.samples[i]
        images = []
        for j, path in enumerate(paths):
            with Image.open(path) as im:
                images.append(im.convert("RGB" if j == 0 else "L"))
        if self.training:
            rgb, depth, pseudo, gt = randomRotation(*randomCrop(*cv_random_flip(*images)))
            rgb = colorEnhance(rgb)
            target = transform(randomPeper(gt))
        else:
            rgb, depth, pseudo = images[:3]
            target = (paths[0].stem, images[-1 if len(paths) == 4 else 0].size[::-1])
        return (transform(rgb) - self.mean) / self.std, transform(depth), transform(pseudo), target
