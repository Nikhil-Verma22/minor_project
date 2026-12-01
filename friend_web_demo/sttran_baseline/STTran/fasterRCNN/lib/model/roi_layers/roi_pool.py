# Port (2026): replaces the Linux/CUDA-only maskrcnn-benchmark `_C.roi_pool_*` with torchvision.ops.roi_pool.
from torch import nn
from torch.nn.modules.utils import _pair
from torchvision.ops import roi_pool as _tv_roi_pool


def roi_pool(input, roi, output_size, spatial_scale):
    return _tv_roi_pool(input, roi.to(input.dtype), _pair(output_size), float(spatial_scale))


class ROIPool(nn.Module):
    def __init__(self, output_size, spatial_scale):
        super(ROIPool, self).__init__()
        self.output_size = output_size
        self.spatial_scale = spatial_scale

    def forward(self, input, rois):
        return roi_pool(input, rois, self.output_size, self.spatial_scale)

    def __repr__(self):
        return "{}(output_size={}, spatial_scale={})".format(self.__class__.__name__, self.output_size, self.spatial_scale)
