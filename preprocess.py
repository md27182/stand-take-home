from pathlib import Path
import numpy as np
from sklearn.cluster import DBSCAN
from plyfile import PlyData, PlyElement

# this file extracts the structures, splits them up into individual point clouds, centers them, and saves them to disk as individual PLY files

def isolate_structures_from_scene(plydata: PlyData, scalar_value_for_structures: float = 6) -> np.ndarray:
    print(f"masking points with scalar_Classification = {scalar_value_for_structures}...")
    points = plydata['vertex'].data
    scalars = points['scalar_Classification']

    # mask out points that don't match the correct scalar_Classification value
    mask = np.isclose(scalars, scalar_value_for_structures)
    structures_np = points[mask]

    print("masking complete")
    return structures_np

def identify_individual_structures(point_cloud: np.ndarray) -> np.ndarray:
    print("executing DBSCAN clustering...")
    points_2d = np.column_stack([point_cloud['x'], point_cloud['y']]) # we only need to use the x and y coordinates of each point for clustering
    db = DBSCAN(eps=3, min_samples=50, n_jobs=-1) # eps=3 was chosen through trial and error, increasing this value will slow down the code significantly
    labels = db.fit_predict(points_2d) # labels is a numpy array of the same length as the number of points in the point cloud, where each element is the cluster label for that point (or -1 if it is considered noise)

    print("DBSCAN clustering complete")
    return labels

def save_individual_structures(structures_np: np.ndarray, labels: np.ndarray, base_dir: Path):
    for i in range(labels.max() + 1):
        structure = structures_np[labels == i]

        # recenter the point cloud -- this is critical to avoid large coordinate values which may not fit in downstream data types!
        raw_points = np.column_stack([structure['x'], structure['y'], structure['z']])
        raw_points = raw_points - np.mean(raw_points, axis=0) 

        structure['x'] = raw_points[:, 0]
        structure['y'] = raw_points[:, 1]
        structure['z'] = raw_points[:, 2]

        output_ply = PlyData([PlyElement.describe(structure, 'vertex')])
        output_ply.write(str(base_dir / f"data/structure_{i}.ply"))

def main():
    # Load point cloud
    base_dir = Path(__file__).resolve().parent
    pointcloud_file = base_dir / "data" / "classified_points_sample.ply"
    plydata = PlyData.read(str(pointcloud_file))
    print("loaded ply file")

    # isolate the structures from the rest of the scene using the scalar_Classification property of the ply file
    structures_np = isolate_structures_from_scene(plydata)

    # perform DBSCAN clustering to separate the structures into individual point clouds, one for each structure
    labels = identify_individual_structures(structures_np)

    # save the individual structures to disk as PLY files, this function also recenters each output point cloud
    save_individual_structures(structures_np, labels, base_dir)


if __name__ == "__main__":
    main()
