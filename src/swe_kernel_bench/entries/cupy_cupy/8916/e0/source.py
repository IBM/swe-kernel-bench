# Upstream legal notices.
# Copyright (c) 2015 Preferred Infrastructure, Inc.
# Copyright (c) 2015 Preferred Networks, Inc.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
# THE SOFTWARE.
#
# End upstream legal notices.

import cupy


def _unravel_loop_index(var_name, ndim, uint_t="unsigned int"):
    """
    declare a multi-index array in_coord and unravel the 1D index, i into it.
    This code assumes that the array is a C-ordered array.
    """

    if ndim == 1:
        code = f"""
        {uint_t} in_coord[1];
        in_coord[0] = i;\n"""
        return code

    code = f"""
        {uint_t} in_coord[{ndim}];
        {uint_t} s, t, idx = i;"""
    for j in range(ndim - 1, 0, -1):
        code += f"""
        s = {var_name}.shape()[{j}];
        t = idx / s;
        in_coord[{j}] = idx - t * s;
        idx = t;"""
    code += """
        in_coord[0] = idx;\n"""
    return code


@cupy.memoize(for_each_device=True)
def get_bbox_coords_kernel(coord_dtype, ndim):
    coord_dtype = cupy.dtype(coord_dtype)

    uint_t = (
        "unsigned int" if coord_dtype.itemsize <= 4 else "unsigned long long"
    )

    source = f"""
        // empirically found that scipy's find_objects ignores negative values
        if (image[i] > 0) {{
            {uint_t} offset = 0;"""
    source += _unravel_loop_index("image", ndim, uint_t=uint_t)
    for d in range(ndim):
        source += f"""
            offset = (image[i] - 1) * {2 * ndim} + {2*d};
            // store interleaved minima/maxima
            atomicMin(&bbox[offset], in_coord[{d}]);
            atomicMax(&bbox[offset + 1], in_coord[{d}] + 1);"""
    source += """
          }\n"""

    inputs = "raw X image"
    outputs = f"raw {coord_dtype.name} bbox"
    name = f"cucim_bbox_{ndim}d_{coord_dtype.char}"
    return cupy.ElementwiseKernel(
        inputs, outputs, source, name=name
    )


def source_impl(*, image, max_label, coord_dtype):
    coord_dtype = cupy.dtype(coord_dtype)
    bbox_coords_kernel = get_bbox_coords_kernel(coord_dtype, image.ndim)

    ndim = image.ndim
    # 0 is the correct initial value for coordinate maxima
    bbox_coords = cupy.zeros((max_label, 2 * ndim), dtype=coord_dtype)

    # Initialize value for coordinate minima. Note that the order of
    # coordinates on axis 1 is min_0, max_0, min_1, max_1 ... min_n, max_n.
    int_max = cupy.iinfo(coord_dtype).max
    bbox_coords[:, ::2] = int_max

    # make a copy if the inputs are not already C-contiguous
    if not image.flags.c_contiguous:
        image = cupy.ascontiguousarray(image)

    bbox_coords_kernel(image, bbox_coords, size=image.size)
    return bbox_coords
