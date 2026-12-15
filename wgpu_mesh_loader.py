import pymeshlab
from  wgpu_texture import Texture 
import os

def load_mesh(filename, textures=[]):
    global ms
    global mesh
    # Load the mesh using PyMeshLab
    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(filename)
    mesh = ms.current_mesh()

    # Extract vertices, faces, and texture coordinates
    ms.apply_filter("compute_normal_per_face")
    ms.apply_filter("compute_normal_per_vertex")
    
    tcoord = None
    texture= None

    if  mesh.has_wedge_tex_coord():
        ms.apply_filter("compute_texcoord_transfer_wedge_to_vertex")
        tcoord = mesh.vertex_tex_coord_matrix()
        if mesh.textures():
            texture_dict = mesh.textures()
            texture_name = next(iter(texture_dict.keys()))  # Get the first key    
            texture_name = os.path.join(os.path.dirname(filename), os.path.basename(texture_name))
            texture = Texture.from_file(texture_name)

        else:
            print("Mesh has wedge texture coordinates but no textures found. Resorting to default texture.")
            texture_name = os.path.join(os.path.dirname(filename), textures[0])
            texture = Texture.from_file(texture_name, srgb=True, flip_y=True   )


    vertices = mesh.vertex_matrix()
    faces = mesh.face_matrix()
    vertex_normals = mesh.vertex_normal_matrix()

    vertex_colors = None
    if  mesh.has_vertex_color():
        vertex_colors = mesh.vertex_color_matrix()

    # Compute the bounding box
    bbox_min = vertices.min(axis=0)
    bbox_max = vertices.max(axis=0)
    print(f"Bounding Box Min: {bbox_min}")
    print(f"Bounding Box Max: {bbox_max}")

    # Compute the diagonal length of the bounding box
    diagonal_length = ((bbox_max - bbox_min) ** 2).sum() ** 0.5
    print(f"Bounding Box Diagonal Length: {diagonal_length}")

    print(f"vertices: {len(vertices) }")
    print(f"faces: {len(faces)}")

    return vertices, faces, vertex_normals, tcoord, vertex_colors, bbox_min,bbox_max,texture

