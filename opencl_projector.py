# obj_loader.py
import numpy as np
import pyopencl as cl

kernel_code = """
float4 mat_mul(const __global float *m, float4 v) {
    float4 res;
    res.x = m[0]*v.x + m[4]*v.y + m[8]*v.z + m[12]*v.w;
    res.y = m[1]*v.x + m[5]*v.y + m[9]*v.z + m[13]*v.w;
    res.z = m[2]*v.x + m[6]*v.y + m[10]*v.z + m[14]*v.w;
    res.w = m[3]*v.x + m[7]*v.y + m[11]*v.z + m[15]*v.w;
    return res;
}
__kernel void project(__global const float4 *vertices, __global float2 *output, __global const float *modelview, __global const float *projection) {
    int gid = get_global_id(0);
    float4 pos = vertices[gid];
    pos = mat_mul(modelview, pos);
    pos = mat_mul(projection, pos);
    if (pos.w != 0) {
        pos /= pos.w;
    }
    output[gid] = pos.xy;
}
"""
class ProjectionKernelManager:
    def __init__(self, platform_name=None, device_type=cl.device_type.GPU):
        # ── same platform / device / context / queue setup as before ──
        platforms = cl.get_platforms()
        if not platforms:
            raise RuntimeError("No OpenCL platforms found.")
        
        if platform_name:
            platform = next((p for p in platforms if platform_name in p.name), None)
            if not platform:
                raise ValueError(f"Platform '{platform_name}' not found.")
        else:
            platform = platforms[0]
        
        devices = platform.get_devices(device_type=device_type)
        if not devices:
            raise RuntimeError(f"No {device_type} devices found on {platform.name}.")
        
        self.ctx = cl.Context(devices)
        self.queue = cl.CommandQueue(self.ctx)
        
        # Build once
        self.prg = cl.Program(self.ctx, kernel_code).build()
        self.kernel = self.prg.project
        
        # We will create buffers later (when we know the size)
        self.input_buf = None
        self.output_buf = None
        self.modelview_buf = None
        self.projection_buf = None

    def project(self, vertices_np, modelview_np, projection_np):
        """
        Project vertices using the stored kernel.
        vertices_np:     (N,3) or (N,4) numpy float32 array
        modelview_np:    (4,4) numpy float32 array
        projection_np:   (4,4) numpy float32 array
        Returns:         (N,2) projected points as numpy array
        """
        N = len(vertices_np)
        
        # Make sure vertices are homogeneous (x,y,z,1)
        if vertices_np.shape[1] == 3:
            vertices_h = np.hstack((vertices_np, np.ones((N, 1), dtype=np.float32)))
        else:
            vertices_h = vertices_np.astype(np.float32)
        
        # Create / resize buffers if needed (or always recreate for simplicity)
        mf = cl.mem_flags
        self.input_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=vertices_h)
        self.output_buf = cl.Buffer(self.ctx, mf.WRITE_ONLY, N * 8)  # float2 = 2×4 bytes
        
        modelview_f = modelview_np.flatten(order='F').astype(np.float32)
        projection_f = projection_np.flatten(order='F').astype(np.float32)
        
        self.modelview_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=modelview_f)
        self.projection_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=projection_f)
        
        # Run kernel
        self.kernel(self.queue, (N,), None,
                    self.input_buf,
                    self.output_buf,
                    self.modelview_buf,
                    self.projection_buf)
        
        self.queue.finish()
        
        # Get result back
        projected = np.empty((N, 2), dtype=np.float32)
        cl.enqueue_copy(self.queue, projected, self.output_buf).wait()
        
        return projected