# Port (2026): replaces the Linux/CUDA-only maskrcnn-benchmark `_C.roi_align_*` with torchvision.
# The original kernel is the legacy *unaligned* RoIAlign (no -0.5 pixel offset), which is
# exactly torchvision.ops.roi_align(..., aligned=False). rois: Tensor[K, 5] = (batch_idx, x1, y1, x2, y2).
from torch import nn
from torch.nn.modules.utils import _pair
from torchvision.ops import roi_align as _tv_roi_align


def roi_align(input, roi, output_size, spatial_scale, sampling_ratio):
    return _tv_roi_align(input, roi.to(input.dtype), _pair(output_size), float(spatial_scale), int(sampling_ratio), aligned=False)


class ROIAlign(nn.Module):
    def __init__(self, output_size, spatial_scale, sampling_ratio):
        super(ROIAlign, self).__init__()
        self.output_size = output_size
        self.spatial_scale = spatial_scale
        self.sampling_ratio = sampling_ratio

    def forward(self, input, rois):
        return roi_align(input, rois, self.output_size, self.spatial_scale, self.sampling_ratio)

    def __repr__(self):
        return "{}(output_size={}, spatial_scale={}, sampling_ratio={})".format(
            self.__class__.__name__, self.output_size, self.spatial_scale, self.sampling_ratio)
