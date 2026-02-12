import numpy as np
import pyopencl as cl


class ProjectionKernelManager:
    """
    Manages an OpenCL kernel for perspective projection + modelview transform of vertices.
    
    Features:
    - Reuses the same context, program and kernel
    - Creates buffers on-demand (per call) → supports variable vertex count
    - Returns projected 2D points as numpy array [N, 2]
    - Optional: normalized device coordinates (-1..1) or pixel coordinates
    
    Usage:
        manager = ProjectionKernelManager()
        projected = manager.project(vertices, modelview, projection)
    """

    KERNEL_CODE = """
    float4 mat_mul(const __global float *m, float4 v) {
        float4 res;
        res.x = m[0]*v.x + m[4]*v.y + m[8]*v.z + m[12]*v.w;
        res.y = m[1]*v.x + m[5]*v.y + m[9]*v.z + m[13]*v.w;
        res.z = m[2]*v.x + m[6]*v.y + m[10]*v.z + m[14]*v.w;
        res.w = m[3]*v.x + m[7]*v.y + m[11]*v.z + m[15]*v.w;
        return res;
    }

    __kernel void project(
        __global const float4 *vertices,
        __global float2 *output,
        __global const float *modelview,
        __global const float *projection)
    {
        int gid = get_global_id(0);
        float4 pos = vertices[gid];
        
        // Apply modelview
        pos = mat_mul(modelview, pos);
        
        // Apply projection
        pos = mat_mul(projection, pos);
        
        // Perspective divide (avoid div-by-zero)
        if (fabs(pos.w) > 1e-6f) {
            pos.xyz /= pos.w;
        } else {
            pos.xy = (float2)(0.0f, 0.0f);  // or handle differently
        }
        
        output[gid] = pos.xy;
    }
    """

    def __init__(self, platform_idx=0, device_type=cl.device_type.GPU):
        """
        Args:
            platform_idx: Which OpenCL platform to use (usually 0)
            device_type:   cl.device_type.GPU / CPU / ALL
        """
        platforms = cl.get_platforms()
        if not platforms:
            raise RuntimeError("No OpenCL platforms found.")
        if platform_idx >= len(platforms):
            raise ValueError(f"Platform index {platform_idx} out of range.")

        platform = platforms[platform_idx]
        devices = platform.get_devices(device_type=device_type)
        if not devices:
            raise RuntimeError(f"No {device_type} devices found on platform {platform.name}")

        self.ctx = cl.Context(devices)
        self.queue = cl.CommandQueue(self.ctx)

        # Build program once
        self.prg = cl.Program(self.ctx, self.KERNEL_CODE).build()
        self.kernel = self.prg.project   # Reuse kernel instance → avoids RepeatedKernelRetrieval warning

        print(f"Initialized ProjectionKernelManager on {devices[0].name} ({platform.name})")

    def project(
        self,
        vertices: np.ndarray,          # [N, 4] or [N, 3] homogeneous or xyz
        modelview: np.ndarray,         # 4×4 model-view matrix
        projection: np.ndarray,        # 4×4 projection matrix
        output_pixel_coords: bool = False,   # If True, map from [-1,1] → [0, width/height]
        width: int = 1920,             # only used if output_pixel_coords=True
        height: int = 1080
    ) -> np.ndarray:
        """
        Project vertices using modelview + projection.
        Returns: np.array [N, 2] of projected 2D points (NDC or pixel space)
        """
        N = len(vertices)

        # Ensure vertices are float4 (homogeneous)
        if vertices.shape[1] == 3:
            vertices_h = np.hstack([vertices, np.ones((N, 1), dtype=np.float32)])
        elif vertices.shape[1] == 4:
            vertices_h = vertices.astype(np.float32)
        else:
            raise ValueError("vertices must be [N,3] or [N,4]")

        # Flatten matrices (column-major order expected by OpenCL kernel)
        mv_flat = modelview.astype(np.float32).ravel(order='F')
        proj_flat = projection.astype(np.float32).ravel(order='F')

        # Create buffers (per call - safe for variable size)
        mf = cl.mem_flags
        vertices_buf = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=vertices_h)
        output_buf   = cl.Buffer(self.ctx, mf.WRITE_ONLY, N * 8)  # float2 = 8 bytes
        mv_buf       = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=mv_flat)
        proj_buf     = cl.Buffer(self.ctx, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=proj_flat)

        # Enqueue kernel
        global_size = (N,)
        self.kernel(
            self.queue,
            global_size,
            None,                    # local size = None → driver chooses
            vertices_buf,
            output_buf,
            mv_buf,
            proj_buf
        )

        # Get result back
        projected = np.empty((N, 2), dtype=np.float32)
        cl.enqueue_copy(self.queue, projected, output_buf).wait()

        # Optional: map from NDC [-1,1] to pixel coordinates [0,width]×[0,height]
        if output_pixel_coords:
            projected[:, 0] = (projected[:, 0] * 0.5 + 0.5) * width
            projected[:, 1] = (1.0 - (projected[:, 1] * 0.5 + 0.5)) * height   # flip y

        return projected


# ───────────────────────────────────────────────
#                   Quick test / usage example
# ───────────────────────────────────────────────

if __name__ == "__main__":
    # Dummy data
    N = 1000
    vertices = np.random.randn(N, 3).astype(np.float32)  # xyz
    modelview = np.eye(4, dtype=np.float32)
    projection = np.eye(4, dtype=np.float32)  # replace with real proj matrix

    manager = ProjectionKernelManager()

    projected_2d = manager.project(
        vertices,
        modelview,
        projection,
        output_pixel_coords=True,
        width=1920,
        height=1080
    )

    print("Projected shape:", projected_2d.shape)
    print("First few points:\n", projected_2d[:5])