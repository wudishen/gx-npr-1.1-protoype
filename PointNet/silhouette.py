import cv2
import numpy as np

def extract_silhouette_cpu(points_2d, width=1024, height=1024, thickness=2, dilation_iters=1):
    """
    Extracts the silhouette (outer contour) from a cloud of 2D points using CPU.
    
    Args:
        points_2d: np.ndarray [N, 2] float32, coordinates expected in [0, width] × [0, height]
        width, height: Output image resolution (higher = more precise, but slower)
        thickness: How thick to draw points (helps connect sparse clouds)
        dilation_iters: Number of dilation iterations to close small gaps
    
    Returns:
        np.ndarray [L, 2] float32 — the longest contour points (or empty array if none found)
    """
    # Create empty binary image
    img = np.zeros((height, width), dtype=np.uint8)

    # Convert points to integer pixel coordinates
    pts = np.round(points_2d).astype(np.int32)

    # Filter out points outside image bounds (safety)
    valid = (pts[:, 0] >= 0) & (pts[:, 0] < width) & (pts[:, 1] >= 0) & (pts[:, 1] < height)
    pts = pts[valid]

    if len(pts) == 0:
        return np.array([])

    # Draw thick points — this approximates a filled shape when points are dense
    cv2.drawContours(img, [pts.reshape(-1, 1, 2)], -1, color=255, thickness=thickness)

    # Dilate to connect nearby points / small gaps
    kernel = np.ones((3, 3), np.uint8)
    img = cv2.dilate(img, kernel, iterations=dilation_iters)

    # Find external contours
    contours, _ = cv2.findContours(img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if not contours:
        return np.array([])

    # Select the longest contour (usually the main silhouette)
    main_contour = max(contours, key=len).squeeze()

    return main_contour.astype(np.float32)  # shape: [L, 2]

# ── Test ───────────────────────────────────────────────

if __name__ == "__main__":
    import matplotlib.pyplot as plt

    # Generate a noisy circle + some random points
    theta = np.linspace(0, 2 * np.pi, 800)
    radius = 350
    cx, cy = 512, 512

    x = cx + radius * np.cos(theta) + np.random.normal(0, 10, 800)
    y = cy + radius * np.sin(theta) + np.random.normal(0, 10, 800)

    points = np.column_stack((x, y)).astype(np.float32)

    # Add some noise/outliers
    outliers = np.random.uniform(100, 900, (300, 2)).astype(np.float32)
    points = np.vstack([points, outliers])

    print(f"Input points: {points.shape}")

    # Run extraction
    contour = extract_silhouette_cpu(points, width=1024, height=1024, thickness=3, dilation_iters=1)

    print(f"Contour points: {len(contour)}")

    # Plot
    plt.figure(figsize=(8, 8))
    plt.scatter(points[:, 0], points[:, 1], s=4, c='blue', alpha=0.5, label='Input points')
    
    if len(contour) > 0:
        plt.plot(contour[:, 0], contour[:, 1], 'r-', lw=2, label='Silhouette contour')
        # Close the loop
        plt.plot([contour[-1, 0], contour[0, 0]],
                 [contour[-1, 1], contour[0, 1]], 'r-')

    plt.title("CPU Silhouette Extraction")
    plt.xlabel("X")
    plt.ylabel("Y")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.gca().invert_yaxis()  # screen coords usually top-down
    plt.axis('equal')
    plt.tight_layout()
    plt.show()