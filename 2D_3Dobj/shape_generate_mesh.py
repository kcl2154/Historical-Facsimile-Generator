
import numpy as np
import pyvista as pv
import numpy as np
import open3d as o3d

#bro paywalling info is fucking FOUL in the big 2025
input_path="your_path_to_file/" #the point cloud
output_path="your_path_to_output_folder/" #final mesh location
dataname="sample.xyz"
point_cloud= np.loadtxt(input_path+dataname,skiprows=1)

#transform the point_cloud variable type from Numpy to the Open3D o3d.geometry.PointCloud type for further processing
pcd = o3d.geometry.PointCloud() #instantiates the Open3d point cloud object
pcd.points = o3d.utility.Vector3dVector(point_cloud[:,:3]) #add points
pcd.colors = o3d.utility.Vector3dVector(point_cloud[:,3:6]/255) #add color
pcd.normals = o3d.utility.Vector3dVector(point_cloud[:,6:9]) #add normals


# NumPy array with shape (n_points, 3)
points = np.genfromtxt('points.csv', delimiter=",", dtype=np.float32)
point_cloud = pv.PolyData(points)
mesh = point_cloud.reconstruct_surface()
mesh.save('mesh.stl')