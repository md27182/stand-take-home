from pathlib import Path
import numpy as np
import easy3d

def extract_planes(structure_pc: easy3d.PointCloud, visualize: bool = False) -> easy3d.PointCloud:
    # estimate normals for the structures point cloud
    easy3d.PointCloudNormals.estimate(structure_pc, 16)
    easy3d.PointCloudNormals.reorient(structure_pc, 16)

    # apply RANSAC to detect planes in the point cloud
    ransac = easy3d.PrimitivesRansac()
    ransac.add_primitive_type(easy3d.PrimitivesRansac.PLANE)
    ransac.detect(structure_pc,
            min_support=10,
            dist_threshold=0.005,
            bitmap_resolution=0.02,
            normal_threshold=0.9,
            overlook_probability=0.001,
            )

    # retrieve detected planes
    planes = ransac.get_planes()
    print(f"Number of planes extracted: {len(planes)}")

    if visualize:
        # visualize the extracted planar segments
        viewer = easy3d.Viewer("Easy3D Viewer - Plane extraction")
        viewer.set_usage("") # Optional. Just to hide the lengthy manual in console window
        viewer.add_model(structure_pc)

        # The extracted primitives are also stored in int type vertex property "v:primitive_index".
        # We can color the point cloud by this property.
        structure_pc.renderer().color_by_segmentation("v:primitive_index")

        # Run the viewer
        viewer.run()
    
    return structure_pc

def main():
    base_dir = Path(__file__).resolve().parent
    file = base_dir / "data" / "structure_0.ply"
    structure_pc = easy3d.PointCloudIO.load(str(file))

    structure_pc = extract_planes(structure_pc)

    # save extracted planes
    result_file_name = "extracted_planes_0.bvg"
    output_path = base_dir / "outputs" / result_file_name
    easy3d.PointCloudIO.save(str(output_path), structure_pc)

if __name__ == "__main__":
    main()