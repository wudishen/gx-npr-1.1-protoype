import numpy as np
import pyopencl as cl
import glfw
from OpenGL.GL import *
from OpenGL.GL.shaders import compileProgram, compileShader  # Added for shaders
from scipy.optimize import minimize
from obj_loader import OBJLoader
from opencl_projector import ProjectionKernelManager

# Define cube vertices
#vertices = OBJLoader('mesh/pikachuear1.obj')



loader = OBJLoader('mesh/pikachuear1.obj')


vertices = loader.vertices

# Compute centroid
centroid = np.mean(vertices, axis=0).astype(np.float32)



N = len(vertices)
vertices_h = np.hstack((vertices, np.ones((N, 1), dtype=np.float32)))

# View matrix (initial translation: x=0, y=0, z=-5)
translate_x = 0.0
translate_y = 0.0
z_distance = -5.0
view = np.array([
    [1, 0, 0, translate_x],
    [0, 1, 0, translate_y],
    [0, 0, 1, z_distance],
    [0, 0, 0, 1]
], dtype=np.float32)

# Projection matrix
fov = 45.0
aspect = 800 / 600
near = 0.1
far = 100.0
fy = 1 / np.tan(fov / 2 * np.pi / 180)
fx = fy / aspect
proj = np.array([
    [fx, 0, 0, 0],
    [0, fy, 0, 0],
    [0, 0, (far + near) / (near - far), 2 * far * near / (near - far)],
    [0, 0, -1, 0]
], dtype=np.float32)

manager = ProjectionKernelManager()

# OpenCL setup
platforms = cl.get_platforms()
ctx = cl.Context([platforms[0].get_devices()[0]])
queue = cl.CommandQueue(ctx)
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
program_cl = cl.Program(ctx, kernel_code).build()  # Renamed to avoid conflict with GL program

# Buffers
input_buf = cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=vertices_h)
output_buf = cl.Buffer(ctx, cl.mem_flags.WRITE_ONLY, N * 8) # float2 size
proj_buf = cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=proj.flatten(order='F').astype(np.float32))
#edges_buf = cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=edges)

# Initial model matrix
model = np.eye(4, dtype=np.float32)

# Mouse interaction globals
left_dragging = False
wheel_dragging = False
last_x = 0.0
last_y = 0.0
angle_x = 0.0
angle_y = 0.0
need_recompute = True

# Output array
output_np = np.empty((N, 2), np.float32)
special_np = np.empty((0, 2), dtype=np.float32)  # Added for special points positions

# VBO and IBO
vbo = None
special_vbo = None  # Added for special points
ibo = None

# GL shader program
program = None  # Added

# Special points (indices)
special_indices = []

def subdivide_bezier(positions, t):
    p0 = positions[0]
    p1 = positions[1]
    p2 = positions[2]
    p3 = positions[3]
    a1 = (1 - t) * p0 + t * p1
    a2 = (1 - t) * p1 + t * p2
    a3 = (1 - t) * p2 + t * p3
    b1 = (1 - t) * a1 + t * a2
    b2 = (1 - t) * a2 + t * a3
    c1 = (1 - t) * b1 + t * b2
    left = np.array([p0, a1, b1, c1], dtype=np.float32)
    right = np.array([c1, b2, a3, p3], dtype=np.float32)
    return left, right

def compute_texture_coords(positions):
    # Change of basis matrix M3
    M3 = np.array([
        [1, 0, 0, 0],
        [-3, 3, 0, 0],
        [3, -6, 3, 0],
        [-1, 3, -3, 1]
    ], dtype=np.float32)
  
    # Inverse change of basis M^{-1}_3
    M_inv = np.array([
        [1, 0, 0, 0],
        [1, 1/3.0, 0, 0],
        [1, 2/3.0, 1/3.0, 0],
        [1, 1, 1, 1]
    ], dtype=np.float32)
  
    def compute_d(pos):
        B = np.hstack((pos, np.ones((4, 1), dtype=np.float32)))
        C = M3 @ B
        x = C[:, 0]
        y = C[:, 1]
        w = C[:, 2]
        d0 = np.linalg.det(np.array([[x[3], y[3], w[3]], [x[2], y[2], w[2]], [x[1], y[1], w[1]]]))
        d1 = -np.linalg.det(np.array([[x[3], y[3], w[3]], [x[2], y[2], w[2]], [x[0], y[0], w[0]]]))
        d2 = np.linalg.det(np.array([[x[3], y[3], w[3]], [x[1], y[1], w[1]], [x[0], y[0], w[0]]]))
        d3 = -np.linalg.det(np.array([[x[2], y[2], w[2]], [x[1], y[1], w[1]], [x[0], y[0], w[0]]]))
        return d0, d1, d2, d3
  
    d0, d1, d2, d3 = compute_d(positions)
    Delta = 3 * d2**2 - 4 * d1 * d3
  
    if abs(d1) < 1e-10:
        raise ValueError("d1 near zero, degenerate case not handled")
  
    sub_pos_list = [positions]
  
    if Delta < -1e-10:  # Loop case
        disc_inner = 4 * d1 * d3 - 3 * d2**2
        sqrt_disc = np.sqrt(disc_inner)
        t_d = d2 + sqrt_disc
        t_e = d2 - sqrt_disc
        s_d = 2 * d1
        s_e = 2 * d1
        p_d = t_d / s_d
        p_e = t_e / s_e
        splits = [p for p in [p_d, p_e] if 1e-6 < p < 1 - 1e-6]
        splits = sorted(set(splits))
        if splits:
            current_segments = [(0.0, 1.0, positions)]
            for split in splits:
                new_segments = []
                for start, end, pos in current_segments:
                    if start + 1e-6 < split < end - 1e-6:
                        t_local = (split - start) / (end - start)
                        left, right = subdivide_bezier(pos, t_local)
                        new_segments.append((start, split, left))
                        new_segments.append((split, end, right))
                    else:
                        new_segments.append((start, end, pos))
                current_segments = new_segments
            sub_pos_list = [seg[2] for seg in current_segments]
  
    tex_list = []
    for sub_pos in sub_pos_list:
        d0, d1, d2, d3 = compute_d(sub_pos)
        Delta = 3 * d2**2 - 4 * d1 * d3
        F = np.zeros((4, 4), dtype=np.float32)
        if Delta > 1e-10 or abs(Delta) < 1e-10:  # Serpentine or Cusp
            if Delta > 1e-10:
                sqrt_Delta = np.sqrt(Delta)
                offset = sqrt_Delta / np.sqrt(3)
                tl = d2 + offset
                tm = d2 - offset
            else:  # Cusp
                tl = d2
                tm = d2
            sl = 2 * d1
            sm = 2 * d1
            norm_l = np.sqrt(tl**2 + sl**2)
            if norm_l > 0:
                tl /= norm_l
                sl /= norm_l
            norm_m = np.sqrt(tm**2 + sm**2)
            if norm_m > 0:
                tm /= norm_m
                sm /= norm_m
            else:
                sm = 1.0
            F[0, 0] = tl * tm
            F[0, 1] = tl**3
            F[0, 2] = tm**3
            F[0, 3] = 1
            F[1, 0] = -sm * tl - sl * tm
            F[1, 1] = -3 * sl * tl**2
            F[1, 2] = -3 * sm * tm**2
            F[1, 3] = 0
            F[2, 0] = sl * sm
            F[2, 1] = 3 * sl**2 * tl
            F[2, 2] = 3 * sm**2 * tm
            F[2, 3] = 0
            F[3, 0] = 0
            F[3, 1] = -sl**3
            F[3, 2] = -sm**3
            F[3, 3] = 0
        else:  # Loop
            disc_inner = 4 * d1 * d3 - 3 * d2**2
            sqrt_disc = np.sqrt(disc_inner)
            t_d = d2 + sqrt_disc
            t_e = d2 - sqrt_disc
            s_d = 2 * d1
            s_e = 2 * d1
            F[0, 0] = t_d * t_e
            F[0, 1] = t_d**2 * t_e
            F[0, 2] = t_d * t_e**2
            F[0, 3] = 1
            F[1, 0] = -s_e * t_d - s_d * t_e
            F[1, 1] = -s_e * t_d**2 - 2 * s_d * t_e * t_d
            F[1, 2] = -s_d * t_e**2 - 2 * s_e * t_d * t_e
            F[1, 3] = 0
            F[2, 0] = s_d * s_e
            F[2, 1] = t_e * s_d**2 + 2 * s_e * t_d * s_d
            F[2, 2] = t_d * s_e**2 + 2 * s_d * t_e * s_e
            F[2, 3] = 0
            F[3, 0] = 0
            F[3, 1] = -s_d**2 * s_e
            F[3, 2] = -s_d * s_e**2
            F[3, 3] = 0
        tex_coords = M_inv @ F
        # Orientation test
        if Delta > 1e-10 or abs(Delta) < 1e-10:  # Serpentine or Cusp
            if d1 < 0:
                tex_coords[:, 0] *= -1
                tex_coords[:, 1] *= -1
        else:  # Loop
            p_d = t_d / s_d
            p_e = t_e / s_e
            h0 = p_d * p_e
            h1 = (1 - p_d) * (1 - p_e)
            h = h0 if abs(h0) > abs(h1) else h1
            if d1 * h > 0:
                tex_coords[:, 0] *= -1
                tex_coords[:, 1] *= -1
        tex_list.append(tex_coords)
    return list(zip(sub_pos_list, tex_list))
    

def fit_cubic_bezier(points):
    """
    Fits a cubic Bezier curve to a set of 2D points.
    The first point is P0 and the last point is P3.
    Returns the four control points of the cubic Bezier curve.
    Parameters:
        points (list or np.ndarray): List of [x, y] points.
    Returns:
        np.ndarray: Array of shape (4, 2) containing control points [P0, P1, P2, P3].
    """
    # Convert points to numpy array
    points = np.array(points, dtype=float)
    n = len(points)
    if n < 2:
        raise ValueError("At least two points are required.")
    # Extract P0 and P3
    P0 = points[0]
    P3 = points[-1]
    # Parameterize points by chord length
    distances = np.sqrt(np.sum(np.diff(points, axis=0)**2, axis=1))
    cumulative_dist = np.cumsum(np.concatenate(([0], distances)))
    t = cumulative_dist / cumulative_dist[-1]
    def bezier_curve(t, P0, P1, P2, P3):
        """Evaluate cubic Bezier curve at parameter t."""
        t = np.atleast_1d(t)[:, None]
        P0, P1, P2, P3 = np.array(P0), np.array(P1), np.array(P2), np.array(P3)
        return (1-t)**3 * P0 + 3*(1-t)**2 * t * P1 + 3*(1-t) * t**2 * P2 + t**3 * P3
    def objective(params):
        """Objective function to minimize: sum of squared distances to points."""
        P1 = params[:2]
        P2 = params[2:]
        error = 0
        for i, ti in enumerate(t):
            B = bezier_curve(ti, P0, P1, P2, P3)
            error += np.sum((B - points[i])**2)
        return error
    def constraint(params):
        """Constraint for serpentine: discriminant > 0"""
        P1 = params[:2]
        P2 = params[2:]
        c0 = P0
        c1 = 3 * (P1 - P0)
        c2 = 3 * (P2 - 2 * P1 + P0)
        c3 = P3 - 3 * P2 + 3 * P1 - P0
        def det3(a, b, c):
            return a[0] * (b[1] - c[1]) - a[1] * (b[0] - c[0]) + (b[0] * c[1] - b[1] * c[0])
        d0 = det3(c3, c2, c1)
        d1 = -det3(c3, c2, c0)
        d2 = det3(c3, c1, c0)
        d3 = -det3(c2, c1, c0)
        delta1 = d0 * d2 - d1**2
        delta2 = d1 * d2 - d0 * d3
        delta3 = d1 * d3 - d2**2
        disc = 4 * delta1 * delta3 - delta2**2
        return disc
    # Initial guess for P1 and P2 (linear interpolation between P0 and P3)
    P1_guess = points[int(n/3)] # Roughly 1/3 along the points
    P2_guess = points[int(2*n/3)] # Roughly 2/3 along the points
    initial_guess = np.concatenate([P1_guess, P2_guess])
    # Optimize to find P1 and P2 with constraint
    cons = {'type': 'ineq', 'fun': constraint}
    result = minimize(objective, initial_guess, method='SLSQP', constraints=[cons])
    if not result.success:
        raise RuntimeError("Optimization failed: " + result.message)
    P1 = result.x[:2]
    P2 = result.x[2:]
    # Return control points
    return np.array([P0, P1, P2, P3])

def rotation_matrix(ax, ay):
    ax = ax * np.pi / 180
    ay = ay * np.pi / 180
    rx = np.array([
        [1, 0, 0, 0],
        [0, np.cos(ax), -np.sin(ax), 0],
        [0, np.sin(ax), np.cos(ax), 0],
        [0, 0, 0, 1]
    ], dtype=np.float32)
    ry = np.array([
        [np.cos(ay), 0, np.sin(ay), 0],
        [0, 1, 0, 0],
        [-np.sin(ay), 0, np.cos(ay), 0],
        [0, 0, 0, 1]
    ], dtype=np.float32)
    return ry @ rx

def translation_matrix(tx, ty, tz):
    return np.array([
        [1, 0, 0, tx],
        [0, 1, 0, ty],
        [0, 0, 1, tz],
        [0, 0, 0, 1]
    ], dtype=np.float32)

def model_matrix(ax, ay):
    # Translate to origin (subtract centroid), rotate, translate back
    T_to_origin = translation_matrix(-centroid[0], -centroid[1], -centroid[2])
    R = rotation_matrix(ax, ay)
    T_back = translation_matrix(centroid[0], centroid[1], centroid[2])
    return T_back @ R @ T_to_origin

def mouse_button_callback(window, button, action, mods):
    global left_dragging, wheel_dragging, last_x, last_y
    if button == glfw.MOUSE_BUTTON_LEFT:
        if action == glfw.PRESS:
            left_dragging = True
            last_x, last_y = glfw.get_cursor_pos(window)
        else:
            left_dragging = False
    elif button == glfw.MOUSE_BUTTON_MIDDLE:
        if action == glfw.PRESS:
            wheel_dragging = True
            last_x, last_y = glfw.get_cursor_pos(window)
        else:
            wheel_dragging = False

def cursor_pos_callback(window, x, y):
    global left_dragging, wheel_dragging, last_x, last_y, angle_x, angle_y, translate_x, translate_y, need_recompute
    dx = x - last_x
    dy = y - last_y
    last_x = x
    last_y = y
    if left_dragging:
        # Rotate with left mouse
        angle_y += dx * 0.1
        angle_x += dy * 0.1
        need_recompute = True
    elif wheel_dragging:
        # Translate with middle mouse
        translate_x += dx * 0.005
        translate_y -= dy * 0.005
        # Update view matrix
        global view
        view[0, 3] = translate_x
        view[1, 3] = translate_y
        need_recompute = True

def scroll_callback(window, x_offset, y_offset):
    global z_distance, need_recompute
    # Zoom in/out by adjusting z_distance
    z_distance += y_offset * 0.5
    # Clamp to prevent camera from getting too close or too far
    z_distance = min(max(z_distance, -20.0), -2.0)
    # Update view matrix
    global view
    view[2, 3] = z_distance
    need_recompute = True

def create_shader():
    vertex_code = """
    #version 330 core
    in vec2 position;
    in vec4 texCoord;
    out vec4 vTexCoord;
   
    void main() {
        gl_Position = vec4(position, 0.0, 1.0);
        vTexCoord = texCoord;
    }
    """
    fragment_code =  """
    #version 330 core
    in vec4 vTexCoord;
    out vec4 fragColor; // Changed from gl_FragColor to fragColor
    void main() {
        float k = vTexCoord.x;
        float l = vTexCoord.y;
        float m = vTexCoord.z;
        float f = k * k * k - l * m;
        vec2 grad = vec2(dFdx(f), dFdy(f));
        float delta = length(grad);
        // Define edge as where abs(f) is within delta for anti-aliasing
        float edgeThreshold = delta * 3; // Adjusts edge thickness
        float edge = smoothstep(edgeThreshold, -edgeThreshold, abs(f));
        // Red for edge, transparent elsewhere
        vec4 edgeColor = vec4(1.0, 0.0, 0.0, edge); // Red with anti-aliased alpha
        vec4 backgroundColor = vec4(0.0, 0.0, 0.0, 0.0); // Transparent
        fragColor = mix(backgroundColor, edgeColor, edge); // Changed from gl_FragColor
    }
    """
    vertex = compileShader(vertex_code, GL_VERTEX_SHADER)
    fragment = compileShader(fragment_code, GL_FRAGMENT_SHADER)
    return compileProgram(vertex, fragment)

    """
    #version 330 core
    in vec4 vTexCoord;
    out vec4 fragColor; // Changed from gl_FragColor to fragColor
    void main() {
        
        fragColor = vec4(1.0, 0.0, 0.0, 0.0);  // Changed from gl_FragColor
    }
   
    """

# Compute texture coordinates for the cubic Bezier using Loop-Blinn method (handles serpentine, cusp, and loop)

def compute_projection():
    global model, need_recompute, output_np, special_indices, special_indices1, special_indices2 , special_np, curve_segments,  curve_segments2 ,  curve_segments3,  curve_segments4
    model = model_matrix(angle_x, angle_y)
    modelview = view @ model
    modelview_buf = cl.Buffer(ctx, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=modelview.flatten(order='F').astype(np.float32))
    program_cl.project(queue, (N,), None, input_buf, output_buf, modelview_buf, proj_buf)
    cl.enqueue_copy(queue, output_np, output_buf)
   # print( type(output_np))
   
    special_indices = [0]
    special_indices1 = [0]
    special_indices2 = [0]
    
    # Find two points with largest distance in 2D projection for indices 162-193
    max_dist = -1.0
    max_idx1, max_idx2 = 161, 162 # Default in case no valid pair found
    for i in range(161, 192): # 193 inclusive
        for j in range(i + 1, 192):
            dist = np.sum((output_np[i] - output_np[j]) ** 2) # Squared Euclidean distance
            if dist > max_dist:
                max_dist = dist
                max_idx1, max_idx2 = i, j
    special_indices.extend([max_idx1, max_idx2])
    special_indices1.extend([max_idx1-5*32 , max_idx1-4*32 ,max_idx1-3*32 ,max_idx1-2*32, max_idx1-1*32, max_idx1])
    special_indices2.extend([max_idx2-5*32 , max_idx2-4*32 ,max_idx2-3*32 ,max_idx2-2*32, max_idx2-1*32, max_idx2])

    positions = fit_cubic_bezier(output_np[special_indices1])
    curve_segments = compute_texture_coords(positions)
    positions = fit_cubic_bezier(output_np[special_indices2])
    curve_segments2 = compute_texture_coords(positions)

    special_indices = [0]
    special_indices1 = [0]
    special_indices2 = [0]

    for i in range(354, 385): # 193 inclusive
        for j in range(i + 1, 192):
            dist = np.sum((output_np[i] - output_np[j]) ** 2) # Squared Euclidean distance
            if dist > max_dist:
                max_dist = dist
                max_idx1, max_idx2 = i, j
    special_indices.extend([max_idx1, max_idx2])

    #print(special_indices)
    special_indices1.extend([max_idx1-5*32 , max_idx1-4*32 ,max_idx1-3*32 ,max_idx1-2*32, max_idx1-1*32, max_idx1])
    special_indices2.extend([max_idx2-5*32 , max_idx2-4*32 ,max_idx2-3*32 ,max_idx2-2*32, max_idx2-1*32, max_idx2])
    #print(special_indices1)
    
    #special_np = output_np[special_indices1]  # Added: Extract positions for special points
    #print("RAW DATA fit pos",output_np[special_indices1])
    
    positions = fit_cubic_bezier(output_np[special_indices1])    
    curve_segments3 = compute_texture_coords(positions)
    positions = fit_cubic_bezier(output_np[special_indices2])
    curve_segments4 = compute_texture_coords(positions)

    need_recompute = False

    return curve_segments

def render(window):
    glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
   
    glUseProgram(program)  # Added: Activate shader program

  
    
    # Draw all vertices as points (white, small)
    for i, (seg_pos, seg_tex) in enumerate(curve_segments[:2]):

        glBindVertexArray(vaos[i])
        #print("pos: ", seg_pos)
        seg_indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)

        seg_pos =  np.array([
        seg_pos[0], # Point 0
        seg_pos[1],
        seg_pos[2],
        seg_pos[3]
        ], dtype=np.float32)

        
    
        glBindBuffer(GL_ARRAY_BUFFER, pos_vbos[i])
        glBufferData(GL_ARRAY_BUFFER, seg_pos.nbytes, seg_pos, GL_DYNAMIC_DRAW)
        
        pos_loc = glGetAttribLocation(program, "position")
        if pos_loc >= 0:
            glEnableVertexAttribArray(pos_loc)
            glVertexAttribPointer(pos_loc, 2, GL_FLOAT, GL_FALSE, 0, None)
        else:
            print(f"Warning: 'position' attribute not found in shader")

        glBindBuffer(GL_ARRAY_BUFFER, tex_vbos[i])
        glBufferData(GL_ARRAY_BUFFER, seg_tex.nbytes, seg_tex, GL_DYNAMIC_DRAW)
        tex_loc = glGetAttribLocation(program, "texCoord")
        if tex_loc >= 0:
            glEnableVertexAttribArray(tex_loc)
            glVertexAttribPointer(tex_loc, 4, GL_FLOAT, GL_FALSE, 0, None)
        else:
            print(f"Warning: 'texCoord' attribute not found in shader")

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebos[i])
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, seg_indices.nbytes, seg_indices, GL_DYNAMIC_DRAW)

        glDrawElements(GL_TRIANGLES, len(seg_indices), GL_UNSIGNED_INT, None)

    for i, (seg_pos, seg_tex) in enumerate(curve_segments2[:2]):

        glBindVertexArray(vaos[i])
        #print("pos: ", seg_pos)
        seg_indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)

        seg_pos =  np.array([
        seg_pos[0], # Point 0
        seg_pos[1],
        seg_pos[2],
        seg_pos[3]
        ], dtype=np.float32)

        
    
        glBindBuffer(GL_ARRAY_BUFFER, pos_vbos[i])
        glBufferData(GL_ARRAY_BUFFER, seg_pos.nbytes, seg_pos, GL_DYNAMIC_DRAW)
        
        pos_loc = glGetAttribLocation(program, "position")
        if pos_loc >= 0:
            glEnableVertexAttribArray(pos_loc)
            glVertexAttribPointer(pos_loc, 2, GL_FLOAT, GL_FALSE, 0, None)
        else:
            print(f"Warning: 'position' attribute not found in shader")

        glBindBuffer(GL_ARRAY_BUFFER, tex_vbos[i])
        glBufferData(GL_ARRAY_BUFFER, seg_tex.nbytes, seg_tex, GL_DYNAMIC_DRAW)
        tex_loc = glGetAttribLocation(program, "texCoord")
        if tex_loc >= 0:
            glEnableVertexAttribArray(tex_loc)
            glVertexAttribPointer(tex_loc, 4, GL_FLOAT, GL_FALSE, 0, None)
        else:
            print(f"Warning: 'texCoord' attribute not found in shader")

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebos[i])
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, seg_indices.nbytes, seg_indices, GL_DYNAMIC_DRAW)

        glDrawElements(GL_TRIANGLES, len(seg_indices), GL_UNSIGNED_INT, None)

    for i, (seg_pos, seg_tex) in enumerate(curve_segments3[:2]):

        glBindVertexArray(vaos[i])
        #print("pos: ", seg_pos)
        seg_indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)

        seg_pos =  np.array([
        seg_pos[0], # Point 0
        seg_pos[1],
        seg_pos[2],
        seg_pos[3]
        ], dtype=np.float32)

        
    
        glBindBuffer(GL_ARRAY_BUFFER, pos_vbos[i])
        glBufferData(GL_ARRAY_BUFFER, seg_pos.nbytes, seg_pos, GL_DYNAMIC_DRAW)
        
        pos_loc = glGetAttribLocation(program, "position")
        if pos_loc >= 0:
            glEnableVertexAttribArray(pos_loc)
            glVertexAttribPointer(pos_loc, 2, GL_FLOAT, GL_FALSE, 0, None)
        else:
            print(f"Warning: 'position' attribute not found in shader")

        glBindBuffer(GL_ARRAY_BUFFER, tex_vbos[i])
        glBufferData(GL_ARRAY_BUFFER, seg_tex.nbytes, seg_tex, GL_DYNAMIC_DRAW)
        tex_loc = glGetAttribLocation(program, "texCoord")
        if tex_loc >= 0:
            glEnableVertexAttribArray(tex_loc)
            glVertexAttribPointer(tex_loc, 4, GL_FLOAT, GL_FALSE, 0, None)
        else:
            print(f"Warning: 'texCoord' attribute not found in shader")

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebos[i])
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, seg_indices.nbytes, seg_indices, GL_DYNAMIC_DRAW)

        glDrawElements(GL_TRIANGLES, len(seg_indices), GL_UNSIGNED_INT, None)
        

    for i, (seg_pos, seg_tex) in enumerate(curve_segments4[:2]):

        glBindVertexArray(vaos[i])
        #print("pos: ", seg_pos)
        seg_indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)

        seg_pos =  np.array([
        seg_pos[0], # Point 0
        seg_pos[1],
        seg_pos[2],
        seg_pos[3]
        ], dtype=np.float32)

        
    
        glBindBuffer(GL_ARRAY_BUFFER, pos_vbos[i])
        glBufferData(GL_ARRAY_BUFFER, seg_pos.nbytes, seg_pos, GL_DYNAMIC_DRAW)
        
        pos_loc = glGetAttribLocation(program, "position")
        if pos_loc >= 0:
            glEnableVertexAttribArray(pos_loc)
            glVertexAttribPointer(pos_loc, 2, GL_FLOAT, GL_FALSE, 0, None)
        else:
            print(f"Warning: 'position' attribute not found in shader")

        glBindBuffer(GL_ARRAY_BUFFER, tex_vbos[i])
        glBufferData(GL_ARRAY_BUFFER, seg_tex.nbytes, seg_tex, GL_DYNAMIC_DRAW)
        tex_loc = glGetAttribLocation(program, "texCoord")
        if tex_loc >= 0:
            glEnableVertexAttribArray(tex_loc)
            glVertexAttribPointer(tex_loc, 4, GL_FLOAT, GL_FALSE, 0, None)
        else:
            print(f"Warning: 'texCoord' attribute not found in shader")

        glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebos[i])
        glBufferData(GL_ELEMENT_ARRAY_BUFFER, seg_indices.nbytes, seg_indices, GL_DYNAMIC_DRAW)

        glDrawElements(GL_TRIANGLES, len(seg_indices), GL_UNSIGNED_INT, None)
        
       

        """
        glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, None)  # Modern attrib pointer
        glEnableVertexAttribArray(0)  # Enable attrib
        glPointSize(5)
        glDrawArrays(GL_POINTS, 0, 4)
        glDisableVertexAttribArray(0)  # Disable after draw
        """

    
    """
    output_np2 = output_np[:192, :]

    print(output_np2.shape)

    
    #print(output_np)
    glBindBuffer(GL_ARRAY_BUFFER, pos_vbos[0])
    glBufferData(GL_ARRAY_BUFFER,   output_np2.nbytes,   output_np2, GL_DYNAMIC_DRAW)
    glVertexAttribPointer(0, 2, GL_FLOAT, GL_FALSE, 0, None)  # Modern attrib pointer
    glEnableVertexAttribArray(0)  # Enable attrib
    glPointSize(5)
    glDrawArrays(GL_POINTS, 0, N)
    glDisableVertexAttribArray(0)  # Disable after draw
    """
            
    glBindVertexArray(0)
    glBindBuffer(GL_ARRAY_BUFFER, 0)
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)
   
    glUseProgram(0)  # Added: Deactivate program


# Initialize GLFW


if not glfw.init():
    raise RuntimeError("Failed to initialize GLFW")
    # Create visible window

width, height = 800, 600
window = glfw.create_window(width, height, "Bezier Curve Renderer", None, None)
if not window:
    glfw.terminate()
    raise RuntimeError("Failed to create GLFW window")
glfw.make_context_current(window)
print("OpenGL Context Version:", glGetString(GL_VERSION).decode('utf-8'))
glfw.set_mouse_button_callback(window, mouse_button_callback)
glfw.set_cursor_pos_callback(window, cursor_pos_callback)
glfw.set_scroll_callback(window, scroll_callback)
    # Enable blending




program = create_shader()


# OpenGL setup
glEnable(GL_DEPTH_TEST)
glClearColor(0, 0, 0, 1)

# Removed legacy matrix setup: glMatrixMode, glOrtho, glLoadIdentity

vaos = glGenVertexArrays(2)

pos_vbos = glGenBuffers(2)
tex_vbos = glGenBuffers(2)
ebos = glGenBuffers(2)
for i, vbo in enumerate(pos_vbos):
    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    if not glIsBuffer(vbo):
        raise RuntimeError(f"Failed to generate pos_vbos[{i}] ({vbo})")
    print(f"Bound and verified pos_vbos[{i}]: {vbo}")
glBindBuffer(GL_ARRAY_BUFFER, 0)  # Unbind after checking

for i, vbo in enumerate(tex_vbos):
    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    if not glIsBuffer(vbo):
        raise RuntimeError(f"Failed to generate pos_vbos[{i}] ({vbo})")
    print(f"Bound and verified tex_vbos[{i}]: {vbo}")
glBindBuffer(GL_ARRAY_BUFFER, 0)  # Unbind after checking

for i, vbo in enumerate(ebos):
    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    if not glIsBuffer(vbo):
        raise RuntimeError(f"Failed to generate pos_vbos[{i}] ({vbo})")
    print(f"Bound and verified ebos_vbos[{i}]: {vbo}")
glBindBuffer(GL_ARRAY_BUFFER, 0)  # Unbind after checking

curve_segments = compute_projection()

############################### 
"""
for i, (seg_pos, seg_tex) in enumerate(curve_segments[:2]):  # Limit to 2

    seg_indices = np.array([0, 1, 2, 0, 2, 3], dtype=np.uint32)
    
        
    assert seg_pos.shape[1] == 2, f"seg_pos[{i}] must be (N, 2) for 2D positions"
    assert seg_tex.shape[1] == 4, f"seg_tex[{i}] must be (N, 4) for texture coords"
  #  assert seg_indices.shape[0] == seg_pos.shape[0], f"Mismatched vertex counts in segment {i}"

        # Bind VAO
    glBindVertexArray(vaos[i])

        # Position VBO
    glBindBuffer(GL_ARRAY_BUFFER, pos_vbos[i])
    glBufferData(GL_ARRAY_BUFFER, seg_pos.nbytes, seg_pos, GL_DYNAMIC_DRAW)
    pos_loc = glGetAttribLocation(program, "position")
    if pos_loc >= 0:
        glEnableVertexAttribArray(pos_loc)
        glVertexAttribPointer(pos_loc, 2, GL_FLOAT, GL_FALSE, 0, None)
    else:
        print(f"Warning: 'position' attribute not found in shader")

        # Texture VBO
    glBindBuffer(GL_ARRAY_BUFFER, tex_vbos[i])
    glBufferData(GL_ARRAY_BUFFER, seg_tex.nbytes, seg_tex, GL_DYNAMIC_DRAW)
    tex_loc = glGetAttribLocation(program, "texCoord")
    if tex_loc >= 0:
        glEnableVertexAttribArray(tex_loc)
        glVertexAttribPointer(tex_loc, 4, GL_FLOAT, GL_FALSE, 0, None)
    else:
        print(f"Warning: 'texCoord' attribute not found in shader")

        # Element Buffer Object (EBO)
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, ebos[i])
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, seg_indices.nbytes, seg_indices, GL_DYNAMIC_DRAW)

        # Store metadata
    #index_counts[i] = len(seg_indices)
    #buffer_sizes[i] = (seg_pos.nbytes, seg_tex.nbytes, seg_indices.nbytes)

    # Unbind to avoid accidental state changes
glBindVertexArray(0)
glBindBuffer(GL_ARRAY_BUFFER, 0)
glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)
    
"""
###############################


 
#vaos, pos_vbos, tex_vbos, ebos, index_counts, buffer_sizes = initialize_buffers(curve_segments, program)

while not glfw.window_should_close(window):
    glfw.poll_events()
   
    if need_recompute:
        compute_projection()
   
    render(window)
   
    glfw.swap_buffers(window)
glfw.terminate()
