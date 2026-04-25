# Triton-free stub. Original file used a Triton kernel for euclidean distance
# transform; Triton has no macOS arm64 wheels. edt_triton is only invoked from
# the video tracker path (sam3_tracker_utils), so for image-only inference we
# can ship a stub that raises if it's ever actually called.

import torch


def edt_triton(data: torch.Tensor):
    raise NotImplementedError(
        "edt_triton is unavailable on this platform (Triton has no macOS arm64 "
        "wheels). It is used only for video tracking; image inference should "
        "not reach this path."
    )
