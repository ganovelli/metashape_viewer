
import time
import random
from matplotlib import transforms
from pydash import chunk, now
import labelling as lb
import depth_buffers_lru as db

from OpenGL.GL import glDrawElements
from OpenGL.GL import *
from OpenGL.GLU import *
from OpenGL.GL.shaders import compileProgram, compileShader
from PIL import Image
import ctypes

import glm

import imgui
from imgui.integrations.pygame import PygameRenderer
from tkinter import Tk, filedialog
from  renderable import * 
import numpy as np
import os
import ctypes
import numpy as np
import trackball 
import texture
import metashape_loader
import fbo
import   shaders 


import xml.etree.ElementTree as ET
import numpy as np
import zipfile

from plane import fit_plane, project_point_on_plane
from ctypes import c_uint32, cast, POINTER
import zip_utils

import sys 


import pandas as pd
import os
from collections import Counter
import math

print("Importing libraries...")
import pygame
import json
import pymeshlab
from pygame.locals import *
print("Libraries imported.")



def make_disk(N):
    """
    Returns a float32 array of vertices: (x, y, z)
    Total vertices = N * 3 (one triangle per segment)
    """
    vertices = []

    for i in range(N):
        a0 = 2.0 * math.pi * i / N
        a1 = 2.0 * math.pi * (i + 1) / N

        # center
        vertices.extend([0.0, 0.0, 0.0])

        # first point on circle
        vertices.extend([math.cos(a0), math.sin(a0), 0.0])

        # second point on circle
        vertices.extend([math.cos(a1), math.sin(a1), 0.0])

    return np.array(vertices, dtype=np.float32)

def make_sphere(stacks, slices):
    vertices = []

    for i in range(stacks):
        phi1 = np.pi * i / stacks
        phi2 = np.pi * (i + 1) / stacks

        for j in range(slices):
            theta1 = 2.0 * np.pi * j / slices
            theta2 = 2.0 * np.pi * (j + 1) / slices

            p1 = (
                np.sin(phi1) * np.cos(theta1),
                np.cos(phi1),
                np.sin(phi1) * np.sin(theta1),
            )

            p2 = (
                np.sin(phi2) * np.cos(theta1),
                np.cos(phi2),
                np.sin(phi2) * np.sin(theta1),
            )

            p3 = (
                np.sin(phi2) * np.cos(theta2),
                np.cos(phi2),
                np.sin(phi2) * np.sin(theta2),
            )

            p4 = (
                np.sin(phi1) * np.cos(theta2),
                np.cos(phi1),
                np.sin(phi1) * np.sin(theta2),
            )

            # first triangle
            vertices.extend(p1)
            vertices.extend(p2)
            vertices.extend(p3)

            # second triangle
            vertices.extend(p1)
            vertices.extend(p3)
            vertices.extend(p4)

    return np.array(vertices, dtype=np.float32)

def create_sphere_vao(stacks, slices):
    prev_vao = glGetIntegerv(GL_VERTEX_ARRAY_BINDING)
    prev_array_buffer = glGetIntegerv(GL_ARRAY_BUFFER_BINDING)

    vertices = make_sphere(stacks, slices)
    r = renderable(vao = glGenVertexArrays(1), n_verts = -1 , n_faces = -1 , texture_id = -1)
    glBindVertexArray(r.vao)
    r.n_verts = len(vertices) // 3  # Each vertex has 3 components (x, y, z)
    vbo = glGenBuffers(1)
    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    glBufferData(
        GL_ARRAY_BUFFER,
        vertices.nbytes,
        vertices,
        GL_STATIC_DRAW
    )
    glEnableVertexAttribArray(0)
    glVertexAttribPointer(
        0,                  # attribute index
        3,                  # x,y,z
        GL_FLOAT,
        GL_FALSE,
        3 * 4,              # stride (3 floats)
        ctypes.c_void_p(0)
    )


    glBindBuffer(GL_ARRAY_BUFFER, 0)

    glBindBuffer(GL_ARRAY_BUFFER, prev_array_buffer)
    glBindVertexArray(prev_vao)
    return r 

def create_disk_vao(N):
    vertices = make_disk(N)


    vbo = glGenBuffers(1)

    glBindBuffer(GL_ARRAY_BUFFER, vbo)
    glBufferData(
        GL_ARRAY_BUFFER,
        vertices.nbytes,
        vertices,
        GL_STATIC_DRAW
    )

    # layout(location = 0) vec3 position
    glEnableVertexAttribArray(0)
    glVertexAttribPointer(
        0,                  # attribute index
        3,                  # x,y,z
        GL_FLOAT,
        GL_FALSE,
        3 * 4,              # stride (3 floats)
        ctypes.c_void_p(0)
    )


    glBindBuffer(GL_ARRAY_BUFFER, 0)

    return len(vertices)

def create_buffers_samples(radius):

    prev_vao = glGetIntegerv(GL_VERTEX_ARRAY_BINDING)
    prev_array_buffer = glGetIntegerv(GL_ARRAY_BUFFER_BINDING)

    r = renderable(vao = glGenVertexArrays(1), n_verts = -1 , n_faces = -1 , texture_id = -1)
   
    glBindVertexArray(r.vao)
    r.n_verts = create_disk_vao(16)
    
    transforms = []
    for i,sp in enumerate(lb.sample_points):
        ax_z  = glm.vec3(lb.sample_points[i].normal)
        j = np.argmin(np.abs(ax_z))
        ax_x = glm.vec3(0)
        ax_x[j] = 1
        ax_y = glm.normalize(glm.cross(ax_z, ax_x))
        ax_x = glm.normalize(glm.cross(ax_y, ax_z))

        frame = glm.mat4(1)
        frame[0] = glm.vec4(ax_x*radius*0.5, 0)
        frame[1] = glm.vec4(ax_y*radius*0.5, 0)
        frame[2] = glm.vec4(ax_z, 0) 
        frame[3] = glm.vec4(glm.vec3(sp.position+sp.normal*radius*0.01), 1)

        model = frame
        model = glm.transpose(model) # BUG PATCH, np.asarray will transpose every matrix, so we transpose it here to get the correct layout in the shader
        transforms.append(model)

    transforms_array = np.asarray(transforms, dtype=np.float32).reshape(-1)
    r.instance_vbo_0 = glGenBuffers(1)

    glBindBuffer(GL_ARRAY_BUFFER, r.instance_vbo_0)
    glBufferData(GL_ARRAY_BUFFER, transforms_array.nbytes, transforms_array, GL_STATIC_DRAW)
    
    stride = 64  # 4 vec4 = 64 bytes
    INSTANCE_BASE = 8
    
    for i in range(4):
        glEnableVertexAttribArray(INSTANCE_BASE + i)
        glVertexAttribPointer(
            INSTANCE_BASE + i, 4, GL_FLOAT, GL_FALSE,
            stride, ctypes.c_void_p(i * 16)
        )

        glVertexAttribDivisor(INSTANCE_BASE + i, 1)

    # COLOR attribute
    color = []
    for i,cam in enumerate(lb.sample_points):
        color.append([0,0,0,0.5])
    color_array = np.asarray(color, dtype=np.float32).reshape(-1)
    r.instance_vbo_color = glGenBuffers(1)

    glBindBuffer(GL_ARRAY_BUFFER, r.instance_vbo_color)
    glBufferData(GL_ARRAY_BUFFER, color_array.nbytes, color_array, GL_STATIC_DRAW)

    glEnableVertexAttribArray(INSTANCE_BASE + 4)
    glVertexAttribPointer(
        INSTANCE_BASE + 4, 4, GL_FLOAT, GL_FALSE,
        16, ctypes.c_void_p(0)
        )
    glVertexAttribDivisor(INSTANCE_BASE + 4, 1)


    # INDEX attribute
    index_array = np.array([i+1 for i in range(len(lb.sample_points))], dtype=np.int32)
    r.instance_vbo_2 = glGenBuffers(1)

    glBindBuffer(GL_ARRAY_BUFFER, r.instance_vbo_2)
    glBufferData(GL_ARRAY_BUFFER, index_array.nbytes, index_array, GL_STATIC_DRAW)

    glEnableVertexAttribArray(INSTANCE_BASE + 5)
    glVertexAttribIPointer(
        INSTANCE_BASE + 5,  # attribute location
        1,                  # 1 component per vertex
        GL_INT,             # integer type
        0,                  # stride (0 → tightly packed)
        ctypes.c_void_p(0)
    )
    glVertexAttribDivisor(INSTANCE_BASE + 5, 1)


    # Restore GL state
    glBindBuffer(GL_ARRAY_BUFFER, prev_array_buffer)
    glBindVertexArray(prev_vao)

    return r

def update_buffers_samples_color():
    prev_vao = glGetIntegerv(GL_VERTEX_ARRAY_BINDING)
    prev_array_buffer = glGetIntegerv(GL_ARRAY_BUFFER_BINDING)   
   
    glBindVertexArray(lb.renderable.vao)
    
    color = [
            np.append(
                np.array(lb.labels[sp.label].color[:3], dtype=np.float32) / 255.0,
                0.75
            )
            if sp.label is not None else np.array([0, 0, 0, 0.5], dtype=np.float32)
            for sp in lb.sample_points
            ]


    color_array = np.asarray(color, dtype=np.float32).reshape(-1)

    glBindBuffer(GL_ARRAY_BUFFER, lb.renderable.instance_vbo_color)
    glBufferData(GL_ARRAY_BUFFER, color_array.nbytes, color_array, GL_STATIC_DRAW)
   
    # Restore GL state
    glBindBuffer(GL_ARRAY_BUFFER, prev_array_buffer)
    glBindVertexArray(prev_vao)


def create_buffers_camera():
    
    # Create a new VAO (Vertex Array Object) and bind it
    vertex_array_object = glGenVertexArrays(1)
    glBindVertexArray( vertex_array_object )
    
    # Generate buffers to hold our vertices
    vertex_buffer = glGenBuffers(1)
    glBindBuffer(GL_ARRAY_BUFFER, vertex_buffer)
    
    # Get the position of the 'position' in parameter of our shader and bind it.
    position = glGetAttribLocation(shader0.program, 'aPosition')
    glEnableVertexAttribArray(position)
    
    # Describe the position data layout in the buffer
    glVertexAttribPointer(position, 3, GL_FLOAT, False, 0, ctypes.c_void_p(0))
    

    verts = [ 1,-1, 0,  1, 1, 0, -1, 1, 0, 
              1,-1, 0, -1, 1, 0, -1,-1, 0,
              -0.1,-1,0,  0.0,-1.4,0, 0.1,-1, 0    
            ]

    verts = np.array(verts, dtype=np.float32)

    # Send the data over to the buffer
    glBufferData(GL_ARRAY_BUFFER,verts.nbytes, verts, GL_STATIC_DRAW)
    

    # Unbind the VAO first (Important)
    glBindVertexArray( 0 )
    
    # Unbind other stuff
    glDisableVertexAttribArray(position)
    glBindBuffer(GL_ARRAY_BUFFER, 0)
    return vertex_array_object


def create_buffers_frame():
    
    # Create a new VAO (Vertex Array Object) and bind it
    vertex_array_object = glGenVertexArrays(1)
    glBindVertexArray( vertex_array_object )
    
    # Generate buffers to hold our vertices
    vertex_buffer = glGenBuffers(1)
    glBindBuffer(GL_ARRAY_BUFFER, vertex_buffer)
    
    # Get the position of the 'position' in parameter of our shader and bind it.
    position = glGetAttribLocation(shader0.program, 'aPosition')
    glEnableVertexAttribArray(position)
    
    # Describe the position data layout in the buffer
    glVertexAttribPointer(position, 3, GL_FLOAT, False, 0, ctypes.c_void_p(0))
    
    verts = [0,0,0, 1,0,0, 0,0,0, 0,1,0, 0,0,0, 0,0,1]
    verts = np.array(verts, dtype=np.float32)

    # Send the data over to the buffer
    glBufferData(GL_ARRAY_BUFFER,verts.nbytes, verts, GL_STATIC_DRAW)
    
    # Generate buffers to hold our vertices
    tcoord_buffer = glGenBuffers(1)
    glBindBuffer(GL_ARRAY_BUFFER, tcoord_buffer)
    
    # Get the position of the 'position' in parameter of our shader and bind it.
    position = glGetAttribLocation(shader0.program, 'aColor')
    glEnableVertexAttribArray(position)
    
    # Describe the position data layout in the buffer
    glVertexAttribPointer(position, 3, GL_FLOAT, False, 0, ctypes.c_void_p(0))
    
    col = [1,0,0, 1,0,0, 0,1,0, 0,1,0, 0,0,1, 0,0,1]
    col = np.array(col, dtype=np.float32)

    # Send the data over to the buffer
    glBufferData(GL_ARRAY_BUFFER,col.nbytes, col, GL_STATIC_DRAW)

    # Unbind the VAO first (Important)
    glBindVertexArray( 0 )
    
    # Unbind other stuff
    glDisableVertexAttribArray(position)
    glBindBuffer(GL_ARRAY_BUFFER, 0)
    return vertex_array_object



def create_buffers_fsq():
        
    # Create a new VAO (Vertex Array Object) and bind it
    vertex_array_object = glGenVertexArrays(1)
    glBindVertexArray( vertex_array_object )
    
    # Generate buffers to hold our vertices
    vertex_buffer = glGenBuffers(1)
    glBindBuffer(GL_ARRAY_BUFFER, vertex_buffer)
    
    # Get the position of the 'position' in parameter of our shader and bind it.
    position = glGetAttribLocation(shader_fsq.program, 'aPosition')
    glEnableVertexAttribArray(position)
    
    # Describe the position data layout in the buffer
    glVertexAttribPointer(position, 3, GL_FLOAT, False, 0, ctypes.c_void_p(0))
    
    verts = [-1,-1,0, 1,-1,0, 1,1,0, -1,-1,0, 1,1,0, -1,1,0] 
    verts = np.array(verts, dtype=np.float32)
 
    # Send the data over to the buffer
    glBufferData(GL_ARRAY_BUFFER,verts.nbytes, verts, GL_STATIC_DRAW)
    
    # Unbind other stuff
    glBindBuffer(GL_ARRAY_BUFFER, 0)
    return vertex_array_object

def create_vertex_buffers(verts):

    vert_pos = np.array(verts, dtype=np.float32).flatten()
   
    # Create a new VAO (Vertex Array Object) and bind it
    vertex_array_object = glGenVertexArrays(1)
    glBindVertexArray( vertex_array_object )
    
    # Generate buffers to hold our vertices
    vertex_buffer = glGenBuffers(1)
    glBindBuffer(GL_ARRAY_BUFFER, vertex_buffer)
    
    # Get the position of the 'position' in parameter of our shader and bind it.
    glEnableVertexAttribArray(shaders.aPOSITION_LOC)
    
    # Describe the position data layout in the buffer
    glVertexAttribPointer(shaders.aPOSITION_LOC, 3, GL_FLOAT, False, 0, ctypes.c_void_p(0))
    
    # Send the data over to the buffer
    glBufferData(GL_ARRAY_BUFFER,vert_pos.nbytes, vert_pos, GL_STATIC_DRAW)
    

    # Unbind the VAO first (Important)
    glBindVertexArray( 0 )
    
    # Unbind other stuff
    glDisableVertexAttribArray(shaders.aIDTRIANGLE_LOC)
    glBindBuffer(GL_ARRAY_BUFFER, 0)
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)
    return vertex_array_object


def create_buffers(verts,tcoords,vert_color,inds):
    # Create a new VAO (Vertex Array Object) and bind it
    vertex_array_object = glGenVertexArrays(1)
    glBindVertexArray( vertex_array_object )

    
    

    if tcoords is not None:
        
        # Generate buffers to hold our texcoord
        tcoord_buffer = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, tcoord_buffer)
        
        # Get the position of the 'texcoord' in parameter of our shader and bind it.
        glEnableVertexAttribArray(shaders.aTEXCOORD_LOC)
        
        # Describe the texcoord data layout in the buffer
        glVertexAttribPointer(shaders.aTEXCOORD_LOC, 2, GL_FLOAT, False, 0, ctypes.c_void_p(0))
        
        # Send the data over to the buffer
        tcoords = np.asarray(tcoords, dtype=np.float32).flatten()
        glBufferData(GL_ARRAY_BUFFER,tcoords.nbytes, tcoords, GL_STATIC_DRAW)


    if vert_color is not None:
        

        # Generate buffers to hold our texcoord
        vcol_buffer = glGenBuffers(1)
        glBindBuffer(GL_ARRAY_BUFFER, vcol_buffer)
        
        # Get the position of the 'texcoord' in parameter of our shader and bind it.
        glEnableVertexAttribArray(shaders.aCOLOR_LOC)
        
        # Describe the texcoord data layout in the buffer
        glVertexAttribPointer(shaders.aCOLOR_LOC, 3, GL_FLOAT, False, 0, ctypes.c_void_p(0))
        
        # Send the data over to the buffer
        vert_color = np.asarray(vert_color, dtype=np.float32)
        vert_color = vert_color[:, :3]      # keep only RGB
        vert_color = vert_color.flatten()

        glBufferData(GL_ARRAY_BUFFER,vert_color.nbytes, vert_color, GL_STATIC_DRAW)


    # Generate buffers to hold our vertices
    vertex_buffer = glGenBuffers(1)
    glBindBuffer(GL_ARRAY_BUFFER, vertex_buffer)
    
    # Get the position of the 'position' in parameter of our shader and bind it.
    glEnableVertexAttribArray(shaders.aPOSITION_LOC)
    
    # Describe the position data layout in the buffer
    glVertexAttribPointer(shaders.aPOSITION_LOC, 3, GL_FLOAT, False, 0, ctypes.c_void_p(0))
    
    # Send the data over to the buffer
    verts = np.asarray(verts, dtype=np.float32).flatten()
    glBufferData(GL_ARRAY_BUFFER,verts.nbytes, verts, GL_STATIC_DRAW)
    
    # Generate buffers to hold our triangle ids
    triangle_buffer = glGenBuffers(1)
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, triangle_buffer)

    # Send the data over to the buffer
    inds = np.asarray(inds, dtype=np.int32).flatten()
    glBufferData(GL_ELEMENT_ARRAY_BUFFER, inds.nbytes, inds, GL_STATIC_DRAW)

    # Unbind the VAO first (Important)
    glBindVertexArray( 0 )
    
    # Unbind other stuff
    glDisableVertexAttribArray(shaders.aIDTRIANGLE_LOC)
    glBindBuffer(GL_ARRAY_BUFFER, 0)
    glBindBuffer(GL_ELEMENT_ARRAY_BUFFER, 0)
    return vertex_array_object



def window_to_NDC(sensor,x_wnd, y_wnd):
    x_vp = x_wnd - viewport[0]
    y_vp = y_wnd - viewport[1]
    x_img = x_vp / float(viewport[2]) 
    y_img = (viewport[3] - y_vp) / float(viewport[3]) 

    x_img = x_img * 2.0 -1.0 
    y_img = y_img * 2.0 -1.0

    return x_img, y_img

def NDC_to_image(sensor,x_ndc, y_ndc):
    global curr_zoom
    global tra

    x_img = (x_ndc - tra.x) / curr_zoom
    y_img = (y_ndc - tra.y) / curr_zoom

    x_img = (x_img + 1.0) / 2.0 * sensor.resolution["width"]
    y_img = (y_img + 1.0) / 2.0 * sensor.resolution["height"]

    return x_img, y_img


def set_selected_samples(chunk,unset=False):
    global start_sel_x
    global start_sel_y
    global end_sel_x
    global end_sel_y
    s_sel_x,s_sel_y = window_to_NDC(chunk.sensors[chunk.cameras[id_camera].sensor_id],start_sel_x, start_sel_y)
    e_sel_x,e_sel_y = window_to_NDC(chunk.sensors[chunk.cameras[id_camera].sensor_id],end_sel_x, end_sel_y)

    s_sel_x,s_sel_y = NDC_to_image(chunk.sensors[chunk.cameras[id_camera].sensor_id],s_sel_x, s_sel_y)
    e_sel_x,e_sel_y = NDC_to_image(chunk.sensors[chunk.cameras[id_camera].sensor_id],e_sel_x, e_sel_y)

    for i,p2d in enumerate(chunk.cameras[id_camera].projecting_samples_pos):
        min_x = min(s_sel_x, e_sel_x)
        max_x = max(s_sel_x, e_sel_x)
        min_y = min(s_sel_y, e_sel_y)
        max_y = max(s_sel_y, e_sel_y)

        if min_x <= p2d[0] <= max_x and min_y <= p2d[1] <= max_y:
            g_i = chunk.cameras[id_camera].projecting_samples_ids[i]
            if unset:
                if lb.sample_points[g_i].label != None:
                    lb.labels[lb.sample_points[g_i].label].occurrences -= 1

                lb.sample_points[g_i].label = None
                lb.sample_points[g_i].from_camera = [-1, -1]
            else:
                if lb.sample_points[g_i].label != current_label:
                    lb.labels[current_label].occurrences += 1
                lb.sample_points[g_i].label = current_label
                lb.sample_points[g_i].from_camera = [0, id_camera]
                updated_samples.append(g_i)



def display_image(chunk,id_camera):
        global mask_zoom
        global mask_xpos
        global mask_ypos
        global W
        global H
        global curr_zoom
        global curr_center
        global curr_tra
        global tra_xstart
        global tra_ystart
        global shader_basic
        global start_sel_x
        global start_sel_y
        global end_sel_x
        global end_sel_y
        global current_label
        global tra
        

        sensor = chunk.sensors[chunk.cameras[id_camera].sensor_id]
        
        current_unit = glGetIntegerv(GL_ACTIVE_TEXTURE)
        current_texture = glGetIntegerv(GL_TEXTURE_BINDING_2D)
        glBindFramebuffer(GL_FRAMEBUFFER,0)
        glClearColor (1.0, 1.0, 1.0, 1.0)
        #glViewport(0,0,W,H)
        set_viewport(True)
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        glUseProgram(shader_fsq.program)
        glUniform1i(shader_fsq.uni("resolution_width"), sensor.resolution["width"])
        glUniform1i(shader_fsq.uni("resolution_height"), sensor.resolution["height"])


        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, texture_IMG_id)
        glUniform1i(shader_fsq.uni("uColorTex"),0)

        # Get the currently bound texture on GL_TEXTURE_2D
        
        # Get the current zoom and center
        c = glm.vec2(mask_xpos / float(W) * 2.0 - 1.0,(H - mask_ypos) / float(H) * 2.0 - 1.0)

        if is_translating:
            old_curr_tra = curr_tra
            curr_tra = c -  glm.vec2(tra_xstart / float(W) * 2.0 - 1.0,(H - tra_ystart) / float(H) * 2.0 - 1.0)
        

        # Apply the mask zoom and center to the current zoom and cent
         
        curr_zoom = curr_zoom * mask_zoom
        curr_zoom = max(curr_zoom,1)

        curr_center = (curr_center-c)*mask_zoom + c  
        tra = curr_center + curr_tra

        if not is_translating:
            curr_center = tra
            curr_tra = glm.vec2(0.0, 0.0)

        if is_translating:
            #check if the translation can be done
            if (1+tra.x) > curr_zoom or (1-tra.x)>curr_zoom or (1+tra.y) > curr_zoom or (1-tra.y)>curr_zoom :
                curr_tra = old_curr_tra
                tra = curr_center + curr_tra
        else:
            limit = curr_zoom - 1

            if abs(tra.x) > limit:
                tra.x = limit if tra.x > 0 else -limit

            if abs(tra.y) > limit:
                tra.y = limit if tra.y > 0 else -limit
 

        mask_zoom = 1.0

        # Set the zoom and center for the full screen quad shader   

        glUniform1f(shader_fsq.uni("uSca"), curr_zoom )
        glUniform2f(shader_fsq.uni("uTra"), tra.x, tra.y)  

        glBindVertexArray(vao_fsq )
        glDrawArrays(GL_TRIANGLES, 0, 6)
        glBindVertexArray(0 )


        glActiveTexture(current_unit)
        glBindTexture(GL_TEXTURE_2D, current_texture)
        glUseProgram(0)

  
        glUseProgram(shader_basic.program)

        dx = 16.0/viewport[2]
        dy = dx *viewport[2]/viewport[3] 
        for i,p2d in enumerate(chunk.cameras[id_camera].projecting_samples_pos):
            px = p2d[0]/float(sensor.resolution["width"])  * 2.0 - 1.0  
            py = p2d[1]/float(sensor.resolution["height"]) * 2.0 - 1.0  
            glUniform2f(shader_basic.uni("uPos"),0.0,0.0)

            px = px * curr_zoom + tra.x
            py = py * curr_zoom + tra.y

            g_i = chunk.cameras[id_camera].projecting_samples_ids[i]
            label_i = lb.sample_points[g_i].label

            c = [255,255,255]
            if  label_i is not None:
                c = lb.labels[  label_i ].color

            glUniform3f(shader_basic.uni("uColor"),c[0]/255.0,c[1]/255.0,c[2]/255.0)
            glBegin(GL_TRIANGLES)
            glVertex3f(px , py   ,  0.2)
            glVertex3f(px-dx, py-dy , -0.2)
            glVertex3f(px+dx, py-dy , -0.2)

            glVertex3f(px , py   ,  0.2)
            glVertex3f(px+dx, py-dy , -0.2)
            glVertex3f(px+dx, py+dy , -0.2)

            glVertex3f(px , py   ,  0.2)
            glVertex3f(px+dx, py+dy , -0.2)
            glVertex3f(px-dx, py+dy , -0.2)

            glVertex3f(px , py   ,  0.2)
            glVertex3f(px-dx, py+dy , -0.2)
            glVertex3f(px-dx, py-dy , -0.2)
            glEnd()

            glUniform3f(shader_basic.uni("uColor"),0,0,1)
            if i == curr_sel_sample_id:
                glBegin(GL_LINE_STRIP)
                glVertex3f(px-dx*1.3, py-dy*1.3 , -0.1)
                glVertex3f(px+dx*1.3, py-dy*1.3 , -0.1)
                glVertex3f(px+dx*1.3, py+dy*1.3 , -0.1)
                glVertex3f(px-dx*1.3, py+dy*1.3 , -0.1)
                glVertex3f(px-dx*1.3, py-dy*1.3 , -0.1)
                glEnd()

        if is_selecting:
            s_sel_x, s_sel_y = window_to_NDC(sensor, start_sel_x, start_sel_y)
            e_sel_x, e_sel_y = window_to_NDC(sensor, end_sel_x, end_sel_y)

            c = lb.labels[current_label ].color
            glUniform3f(shader_basic.uni("uColor"),c[0]/255.0,c[1]/255.0,c[2]/255.0)

            glBegin(GL_LINE_LOOP)
            glVertex3f(s_sel_x, s_sel_y, -0.1)
            glVertex3f(e_sel_x, s_sel_y, -0.1)
            glVertex3f(e_sel_x, e_sel_y, -0.1)
            glVertex3f(s_sel_x, e_sel_y, -0.1)
            glEnd()


        glUseProgram(0)

def get_selected_sample(chunk,id_camera,x,y):
    sensor = chunk.sensors[chunk.cameras[id_camera].sensor_id]    
    x = (x / float(viewport[2]))*2.0-1.0 
    y = (1.0 - y / float(viewport[3]))*2.0-1.0 

    for i,p2d in enumerate(chunk.cameras[id_camera].projecting_samples_pos):
        px = p2d[0]/float(sensor.resolution["width"])  * 2.0 - 1.0  
        py = p2d[1]/float(sensor.resolution["height"]) * 2.0 - 1.0  

        px = px * curr_zoom + curr_center.x + curr_tra.x
        py = py * curr_zoom + curr_center.y + curr_tra.y

        dist =  glm.length(glm.vec2(px,py)-glm.vec2(x,y))

        dist*=viewport[2]
        if dist < 10:
            return i

    return -1

           

def chunk_matrix(chunk):
 
    # take care of the default values
    chunk_rot = [1,0,0,0,1,0,0,0,1]
    chunk_transl = [0,0,0]
    chunk_scal = 1

    if not chunk.rotation is None:
        chunk_rot = chunk.rotation
    if not chunk.translation is None:
        chunk_transl = chunk.translation
    if not chunk.scaling is None:
        chunk_scal = chunk.scaling

    chunk_rot = np.array(chunk_rot)
    chunk_transl = np.array(chunk_transl)

    mat4_np = np.eye(4)
    mat4_np[:3, :3] = chunk_rot.reshape(3, 3)

    chunk_rot_matrix =  glm.transpose(glm.mat4(*mat4_np.flatten()))
    chunk_tra_matrix =  glm.translate(glm.vec3(*chunk_transl))
    chunk_sca_matrix =  glm.scale(glm.vec3(chunk_scal))

    
    return chunk_tra_matrix* chunk_rot_matrix*chunk_sca_matrix


def project_point(sensor, p):
    k1 = sensor.calibration["k1"]
    k2 = sensor.calibration["k2"]
    k3 = sensor.calibration["k3"]
    k4 = sensor.calibration["k4"]
    p1 = sensor.calibration["p1"]
    p2 = sensor.calibration["p2"]
    f = sensor.calibration ["f"]
    cx = sensor.calibration ["cx"]
    cy = -sensor.calibration ["cy"]
    b1 = sensor.calibration ["b1"]
    b2 = sensor.calibration ["b2"]
    resolution_width = sensor.calibration["resolution"]["width"]
    resolution_height = sensor.calibration["resolution"]["height"]


    if p.z <  0.000001:
        return -1,-1

    
    x = p.x/p.z
    y = -p.y/p.z
    r = glm.sqrt(x*x+y*y)
    r2 = r*r

    r_max =  max(resolution_width, resolution_height) / f 
    if (r2 > r_max*r_max):
     return -1,-1
    

    r4 = r2*r2
    r6 = r4*r2
    r8 = r6*r2

    A = (1.0 + k1*r2+k2*r4+k3*r6 + k4*r8 )
    B = (1.0 )

    xp = x * A+ (p1*(r2+2*x*x)+2*p2*x*y) * B
    yp = y * A+ (p2*(r2+2*y*y)+2*p1*x*y) * B

    pix_i = resolution_width*0.5+cx+xp*f+xp*b1+yp*b2
    pix_j = resolution_height*0.5+cy+yp*f

    return round(pix_i), round(pix_j)

def inside_frustum(chunk,camera_id, p):
    camera = chunk.cameras[camera_id]
    sensor = chunk.sensors[camera.sensor_id]
    cm, _ = compute_camera_matrix(chunk,camera_id)

    p_cam = cm * glm.vec4(p[0], p[1], p[2], 1.0)
    pix_i, pix_j = project_point(sensor, glm.vec3(p_cam.x, p_cam.y, p_cam.z))

 #   if( pix_i >sensor.resolution["width"]/4 and pix_i <  sensor.resolution["width"]*3/4 
 #      and pix_j >sensor.resolution["height"]/4 and pix_j < sensor.resolution["height"]*3/4):
 #       return True
    if pix_i >=0 and pix_i < sensor.resolution["width"] and  pix_j >=0 and pix_j < sensor.resolution["height"]:#frustum
         return True

    return False



def project_point_to_camera(chunk,camera_id, p):
    global curr_camera_depth
    camera = chunk.cameras[camera_id]
    sensor = chunk.sensors[camera.sensor_id]
    near = camera.near
    far  = camera.far

    cm, _ = compute_camera_matrix(chunk,camera_id)
    scale_chunk = glm.determinant(chunk_matrix(chunk))**(1.0/3.0)

    p_cam = cm * glm.vec4(p[0], p[1], p[2], 1.0)
    pix_i, pix_j = project_point(sensor, glm.vec3(p_cam.x, p_cam.y, p_cam.z))
    if pix_i >=0 and pix_i < sensor.resolution["width"] and  pix_j >=0 and pix_j < sensor.resolution["height"]:#frustum

        z = -(near+far)/(far-near)  * (-p_cam.z) - 2.0*far*near/(far-near)
        w = -(-p_cam.z)
        pix_z = z/w

        pix_z = pix_z*0.5+0.5; 
            
        comp_z = curr_camera_depth[pix_j][pix_i] #depth test
        if pix_z < comp_z+0.001:
            return pix_i, pix_j

    return -1,-1

def compute_near_far_for_camera(chunk,camera_id, points):
     

    global curr_camera_depth
    camera = chunk.cameras[camera_id]
    sensor = chunk.sensors[camera.sensor_id]
   
    camera.near = chunk.diagonal*0.001

    camera.far = chunk.diagonal

    #near,far = pg.compute_near_far_GPU(lb.sample_points,compute_camera_matrix(chunk,camera_id)[0])
    #print("Near and far for camera ",camera_id," : ",near,far)



from collections import defaultdict

def project_updated_samples_to_cameras(chunk):
   
    global curr_camera_depth
    points2cam = defaultdict(list)

    for  i_sp in  updated_samples :
        sp = lb.sample_points[i_sp]
        if sp.label is not None: #because it may have been unlabelled
            for j, cam in enumerate(chunk.cameras):
                if [chunk.id,j] not in sp.camera_refs:
                    if inside_frustum(chunk,j,sp.position):
                        points2cam[j].append(i_sp)

    for j , pts in  points2cam.items() :  
        for  i_sp in pts:
            sp = lb.sample_points[i_sp]
            curr_camera_depth = compute_camera_depth(chunk, j)
            pix_i, pix_j = project_point_to_camera(chunk, j,sp.position)
            if pix_i > 0:
                sp.camera_refs.append([chunk.id,j])
                sp.projected_coords.append([pix_i,pix_j])
                chunk.cameras[j].projecting_samples_ids.append(i_sp) #which sample point are projected
                chunk.cameras[j].projecting_samples_pos.append([pix_i,pix_j]) #coordinates of the projected sample point in the camera image
                chunk.cameras[j].labelling_state = 1

def fill_projected_samples(chunk):
    for i, sp in enumerate(lb.sample_points):
        for cr in sp.camera_refs:
            if cr[0] == chunk.id:
                chunk.cameras[cr[1]].projecting_samples_ids.append(i)
                chunk.cameras[cr[1]].projecting_samples_pos.append(sp.projected_coords[sp.camera_refs.index(cr)])


def project_samples_to_camera(chunk, camera_id, samples):
    global curr_camera_depth
    for i, sp in enumerate(samples):
        if [chunk.id,camera_id] not in sp.camera_refs:

            curr_camera_depth = compute_camera_depth(chunk, camera_id)    
            pix_i, pix_j = project_point_to_camera(chunk, camera_id,sp.position)
            if pix_i > 0:
                sp.camera_refs.append([chunk.id,camera_id])
                sp.projected_coords.append([pix_i,pix_j])
                chunk.cameras[camera_id].projecting_samples_ids.append(i) #which sample point are projected
                chunk.cameras[camera_id].projecting_samples_pos.append([pix_i,pix_j]) #coordinates of the projected sample point in the camera image
    chunk.cameras[camera_id].samples_projected = True


def compute_camera_matrix(chunk,id_camera):
    cf = glm.transpose(glm.mat4(*chunk.cameras[id_camera].transform))
    camera_frame = chunk_matrix(chunk) * cf
    camera_frame = glm.scale(camera_frame, glm.vec3(1.0/pow(glm.determinant(camera_frame), 1.0/3.0))) # remove scaling to get correct normals
    camera_matrix = glm.inverse(camera_frame)
    return camera_matrix,camera_frame


 
import imageio.v2 as imageio

def compute_camera_depth(chunk, id_camera):
    global fbo_camera
    global depth_buffers

    sensor = chunk.sensors[chunk.cameras[id_camera].sensor_id]
    
    if depth_buffers is None:
        depth_buffers = db.CameraDepths(sensor.resolution["width"],sensor.resolution["height"],1)

    if depth_buffers.get((chunk.id,id_camera)) is not None:
        return depth_buffers.get((chunk.id,id_camera)  )
       
    fbo_camera.create(sensor.resolution["width"],sensor.resolution["height"])  

    glBindFramebuffer(GL_FRAMEBUFFER,fbo_camera.id_fbo)
    glDrawBuffers(2, [GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1])
    
    glViewport(0,0,sensor.resolution["width"],sensor.resolution["height"])
    
    glClearBufferfv(GL_COLOR, 0, [0.0,0.2,0.23,1.0])  # attachment 0
    glClearBufferfv(GL_COLOR, 1, [0.0,0.0,0.0,0.0])  # attachment 0
    glClearBufferfv(GL_DEPTH, 0, [1])

    view_matrix = compute_camera_matrix(chunk,id_camera)[0]

    glUseProgram(shader0.program)
    cm = chunk_matrix(chunk) 
    glUniformMatrix4fv(shader0.uni("uChunk"),1,GL_FALSE, glm.value_ptr(cm))
    glUniformMatrix4fv(shader0.uni("uView"),1,GL_FALSE,  glm.value_ptr(view_matrix))
    glUniform1i(shader0.uni("uMode"),False)
    glUniform1i(shader0.uni("uModeProj"),False)

    if chunk.cameras[id_camera].near == None:
        compute_near_far_for_camera(chunk,id_camera,chunk.models[0].verts)

    set_sensor(shader0,chunk.sensors[chunk.cameras[id_camera].sensor_id],chunk.cameras[id_camera].near,chunk.cameras[id_camera].far )


    glActiveTexture(GL_TEXTURE0)
    for model in chunk.models:
            if model.enabled:
                r = model.renderable
                if r.texture_id != -1:
                    glUniform1i(shader0.uni("uColorMode"), 2)
                else:
                    glUniform1i(shader0.uni("uColorMode"), 0)
                glBindTexture(GL_TEXTURE_2D, r.texture_id)
                glBindVertexArray( r.vao )
                glDrawElements(GL_TRIANGLES, r.n_faces*3, GL_UNSIGNED_INT, None)
                glBindVertexArray( 0 )

    glUseProgram(0)



    data = glReadPixels(0, 0, sensor.resolution["width"], sensor.resolution["height"], GL_DEPTH_COMPONENT, GL_FLOAT)

    depth_buffer = np.frombuffer(data, dtype=np.float32)
    min_depth = depth_buffer.min()
    max_depth = depth_buffer.max()


    depth_buffer = depth_buffer.reshape((sensor.resolution["height"], sensor.resolution["width"]))

 
    glBindFramebuffer(GL_FRAMEBUFFER,0)
    print(f"Depth buffer for chunk {chunk.id} and camera {id_camera} computed. ")
    print(f"Depth buffer min: {min_depth}, max: {max_depth}")

    depth_buffers.add_depth((chunk.id, id_camera), depth_buffer)
    return depth_buffer

def compute_camera_depth_GPU(chunk, id_camera):
    global fbo_camera
    global depth_buffers

    sensor = chunk.sensors[chunk.cameras[id_camera].sensor_id]
       
    fbo_camera.create(sensor.resolution["width"],sensor.resolution["height"])  

    glBindFramebuffer(GL_FRAMEBUFFER,fbo_camera.id_fbo)
    glDrawBuffers(2, [GL_COLOR_ATTACHMENT0, GL_COLOR_ATTACHMENT1])
    
    glViewport(0,0,sensor.resolution["width"],sensor.resolution["height"])
    
    glClearBufferfv(GL_COLOR, 0, [0.0,0.2,0.23,1.0])  # attachment 0
    glClearBufferfv(GL_COLOR, 1, [0.0,0.0,0.0,0.0])  # attachment 0
    glClearBufferfv(GL_DEPTH, 0, [1])

    view_matrix = compute_camera_matrix(chunk,id_camera)[0]

    glUseProgram(shader0.program)
    cm = chunk_matrix(chunk) 
    glUniformMatrix4fv(shader0.uni("uChunk"),1,GL_FALSE, glm.value_ptr(cm))
    glUniformMatrix4fv(shader0.uni("uView"),1,GL_FALSE,  glm.value_ptr(view_matrix))
    glUniform1i(shader0.uni("uMode"),False)
    glUniform1i(shader0.uni("uModeProj"),False)

    if chunk.cameras[id_camera].near == None:
        compute_near_far_for_camera(chunk,id_camera,chunk.models[0].verts)

    set_sensor(shader0,chunk.sensors[chunk.cameras[id_camera].sensor_id],chunk.cameras[id_camera].near,chunk.cameras[id_camera].far )

    glActiveTexture(GL_TEXTURE0)
    for model in chunk.models:
            if model.enabled:
                r = model.renderable
                if r.texture_id != -1:
                    glUniform1i(shader0.uni("uColorMode"), 2)
                else:
                    glUniform1i(shader0.uni("uColorMode"), 0)
                glBindTexture(GL_TEXTURE_2D, r.texture_id)
                glBindVertexArray( r.vao )
                glDrawElements(GL_TRIANGLES, r.n_faces*3, GL_UNSIGNED_INT, None)
                glBindVertexArray( 0 )

    if False:
        depth_data = glReadPixels(
            0,
            0,
            sensor.resolution["width"],
            sensor.resolution["height"],
            GL_DEPTH_COMPONENT,
            GL_FLOAT,
        )
        depth_map = np.frombuffer(depth_data, dtype=np.float32).reshape(
            (sensor.resolution["height"], sensor.resolution["width"])
        )
        depth_image = np.flipud(
            np.clip(depth_map * 255.0, 0, 255).astype(np.uint8)
        )
        Image.fromarray(depth_image).save(f"depth_map.png")

    glUseProgram(0)
    glBindFramebuffer(GL_FRAMEBUFFER,0)
    return fbo_camera.id_depth



def display_chunk( chunk,tb):
    global show_image
    global user_matrix
    global projection_matrix
    global view_matrix
    global user_camera
    global id_camera
    global texture_IMG_id
    global vao_fsq
    global vao_camera
    global project_image
    global W
    global H
    global show_cameras
    global vao_sphere

    fbo_ids.create(W,H)  
    glBindFramebuffer(GL_FRAMEBUFFER,fbo_ids.id_fbo)

    # REdraw  the camera ids in the ncolor attachment 1
    glDrawBuffers(1, [GL_COLOR_ATTACHMENT1])
    glClearBufferfv(GL_COLOR, 0, [0,0.0,0.0,1.0])  # attachment 

    glDrawBuffers(1, [GL_COLOR_ATTACHMENT0])
    
    #glViewport(0,0,W,H)
    set_viewport(not user_camera)

    glClearBufferfv(GL_COLOR, 0, [0.0,0.2,0.23,1.0])  
    glClearBufferfv(GL_DEPTH, 0, [1.0])

    glUseProgram(shader0.program)

    cm = chunk_matrix(chunk) 
    glUniformMatrix4fv(shader0.uni("uChunk"),1,GL_FALSE, glm.value_ptr(cm))

    if(user_camera):
        # a view of the scene
        view_matrix = user_matrix
        #projection_matrix = glm.perspective(glm.radians(45), 1.5,0.1,10)
        glUniformMatrix4fv(shader0.uni("uProj"),1,GL_FALSE, glm.value_ptr(projection_matrix))
        glUniformMatrix4fv(shader0.uni("uTrack"), 1, GL_FALSE, glm.value_ptr(tb_matrix := tb.matrix()))
    else:
        # the view from the current_camera_id
        if chunk.cameras[id_camera].near == None:
            compute_near_far_for_camera(chunk,id_camera,chunk.models[0].verts)
        set_sensor(shader0,chunk.sensors[chunk.cameras[id_camera].sensor_id],chunk.cameras[id_camera].near,chunk.cameras[id_camera].far)
        view_matrix = compute_camera_matrix(chunk,id_camera)[0]
        
    glUniformMatrix4fv(shader0.uni("uView"),1,GL_FALSE,  glm.value_ptr(view_matrix))
    glUniform1i(shader0.uni("uMode"),user_camera)
    glUniform1i(shader0.uni("uModeProj"),False)



    glActiveTexture(GL_TEXTURE0)
    for model in chunk.models:
        if model.enabled:
            r = model.renderable
            if r.texture_id != -1 :
                glUniform1i(shader0.uni("uColorMode"), 2)  
            else:#
                   glUniform1i(shader0.uni("uColorMode"), 0)  #

            glBindTexture(GL_TEXTURE_2D, r.texture_id)
            if(project_image):
                # texture the geometry with the current id_camera image
                glBindTexture(GL_TEXTURE_2D, texture_IMG_id)
                glUniformMatrix4fv(shader0.uni("uViewCam"),1,GL_FALSE,  glm.value_ptr(camera_matrix))
            else:
                # use the texture of the mesh
                glBindTexture(GL_TEXTURE_2D, r.texture_id)

            #draw the geometry
            glBindVertexArray( r.vao ) 
            glDrawElements(GL_TRIANGLES, r.n_faces*3, GL_UNSIGNED_INT, None)
            glBindVertexArray( 0 )


            #draw the sample points in worldspace 3D
            if user_camera and show_samples:
                if hasattr(lb, 'renderable') and lb.renderable.n_verts > 0:
                            glEnable(GL_BLEND)
                            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
                            glUseProgram(shader_frame.program)
                            glUniformMatrix4fv(shader_frame.uni("uProj"),1,GL_FALSE, glm.value_ptr(projection_matrix))
                            glUniformMatrix4fv(shader_frame.uni("uTrack"), 1, GL_FALSE, glm.value_ptr(tb_matrix := tb.matrix()))
                            glUniformMatrix4fv(shader_frame.uni("uView"),1,GL_FALSE,  glm.value_ptr(view_matrix))
                            glUniform1i(shader_frame.uni("uMode"),0)

                            glBindVertexArray(lb.renderable.vao)
                            glDrawArraysInstanced(
                                GL_TRIANGLES,
                                0,
                                lb.renderable.n_verts,
                                len(lb.sample_points)
                            )
                            glBindVertexArray( 0 )
                            glUseProgram(0)
                            glDisable(GL_BLEND)

        
        if not user_camera and not show_image and show_samples:
            glUseProgram(shader0.program)
            glUniform1i(shader0.uni("uColorMode"),1)
            for sp in lb.sample_points:
                matscale = glm.scale(glm.mat4(1),glm.vec3(0.001*chunk.diagonal))
                frame = glm.mat4(1)
                frame[3] = glm.vec4(glm.vec3(sp.position), 1)
                newmat = frame*matscale
                glUniformMatrix4fv(shader0.uni("uChunk"),1,GL_FALSE, glm.value_ptr(newmat))

                c = [255,255,255] 
                if sp.label != None:
                    c = lb.labels[sp.label ].color

                glUniform3f(shader0.uni("uColor"),c[0]/255.0,c[1]/255.0,c[2]/255.0)
          


                glBindVertexArray(vao_sphere.vao)
                glDrawArrays(GL_TRIANGLES, 0, vao_sphere.n_verts)
                glBindVertexArray(0)
            glUniformMatrix4fv(shader0.uni("uChunk"),1,GL_FALSE, glm.value_ptr(cm))
            glUseProgram(0)

    if user_camera and show_cameras:
        glUseProgram(shader_frame.program)
        glUniformMatrix4fv(shader_frame.uni("uProj"),1,GL_FALSE, glm.value_ptr(projection_matrix))
        glUniformMatrix4fv(shader_frame.uni("uTrack"), 1, GL_FALSE, glm.value_ptr(tb_matrix := tb.matrix()))
        glUniformMatrix4fv(shader_frame.uni("uView"),1,GL_FALSE,  glm.value_ptr(view_matrix))
        glUniform1i(shader_frame.uni("uMode"),0)

        glBindVertexArray(chunk.cameras_renderable.vao)
        glDrawArraysInstanced(
             GL_TRIANGLES,
             0,
             9,
             len(chunk.cameras)
         )

        if highligthed_camera_id>= 1:
            scale_factor = 0.006
     #       model = glm.translate( glm.vec3(0,0,1))*glm.scale(glm.vec3(chunk.diagonal*scale_factor)) *glm.translate( glm.vec3(0,0,-1))
            model =  glm.scale(glm.mat4(1),glm.vec3(chunk.diagonal*scale_factor)) 

            glUniformMatrix4fv(shader_frame.uni("uModel"),1,GL_FALSE,  glm.value_ptr(model))            

            camera_frame = compute_camera_matrix(chunk,highligthed_camera_id-1)[1]
            track_mul_frame = tb.matrix()*camera_frame
            glUniformMatrix4fv(shader_frame.uni("uTrack"),1,GL_FALSE, glm.value_ptr(track_mul_frame))

            glUniform1i(shader_frame.uni("uMode"),1)
            glDrawArrays(GL_TRIANGLES, 0, 6)                    
           

        glDepthRange(0.0, 0.999  )

        # REdraw  the camera ids in the ncolor attachment 1
        glDrawBuffers(1, [GL_COLOR_ATTACHMENT1])
        glClearBufferfv(GL_COLOR, 0, [0,0.0,0.0,1.0])  # attachment 

        glUniformMatrix4fv(shader_frame.uni("uProj"),1,GL_FALSE, glm.value_ptr(projection_matrix))
        glUniformMatrix4fv(shader_frame.uni("uTrack"), 1, GL_FALSE, glm.value_ptr(tb_matrix := tb.matrix()))
        glUniformMatrix4fv(shader_frame.uni("uView"),1,GL_FALSE,  glm.value_ptr(view_matrix))
        glUniform1i(shader_frame.uni("uMode"),2)


        glDrawArraysInstanced(
            GL_TRIANGLES,
            0,
            6,
            len(chunk.cameras)
        )

        glDepthRange(0.0, 1 )
        glBindVertexArray(0)
        glUseProgram(0)

   
    glBindVertexArray( 0 )
    glUseProgram(0)   

    if(user_camera == 0 and show_image ):
        #draw the image as a full screen
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)

        glUseProgram(shader_fsq.program)

        glActiveTexture(GL_TEXTURE0)
        glBindTexture(GL_TEXTURE_2D, texture_IMG_id)
        glUniform1i(shader_fsq.uni("uColorTex"),0)

        glBindVertexArray(vao_fsq )
        glDrawArrays(GL_TRIANGLES, 0, 6)
        glBindVertexArray(0 )

        glUseProgram(0)
        glDisable(GL_BLEND)    

    glBindFramebuffer(GL_FRAMEBUFFER,0)

    glBindFramebuffer(GL_READ_FRAMEBUFFER, fbo_ids.id_fbo)
    #glReadBuffer(GL_COLOR_ATTACHMENT1)  
    glBindFramebuffer(GL_DRAW_FRAMEBUFFER, 0)

    glBlitFramebuffer(
        0, 0, W, H,
        0, 0, W, H,
        GL_COLOR_BUFFER_BIT,
        GL_LINEAR
    )



def clicked(x,y):
    global tb 
    y = viewport[3] - y
    depth = glReadPixels(x, y, 1, 1, GL_DEPTH_COMPONENT, GL_FLOAT).item()
    mm = np.array(view_matrix*tb.matrix(), dtype=np.float64).flatten()
    pm = np.array(projection_matrix, dtype=np.float64).flatten()
    p  =gluUnProject(x,y,depth, mm,pm, np.array(viewport, dtype=np.int32))

    p_NDC = np.array([x/float(viewport[2])*2.0-1.0,y/float(viewport[3])*2.0-1.0,-1.0+2.0*depth], dtype=np.float64)
    p_mm = glm.inverse(projection_matrix) * glm.vec4(p_NDC[0],p_NDC[1],p_NDC[2], 1.0)
    p_mm /= p_mm.w
    p_w = glm.inverse(view_matrix) * p_mm
    p_w /= p_w.w
    p = p_w
    return p, depth

def get_id(x, y):
    y = viewport[3] - y
    glBindFramebuffer(GL_FRAMEBUFFER, fbo_ids.id_fbo)
    glReadBuffer(GL_COLOR_ATTACHMENT1)
    id = int(np.frombuffer(glReadPixels(x, y, 1, 1, GL_RED, GL_FLOAT),dtype=np.float32)[0])
    glReadBuffer(GL_COLOR_ATTACHMENT0)
    glBindFramebuffer(GL_FRAMEBUFFER, 0)
    #print(f"clicked id: {id}")
    return id
    
def load_camera_image( chunk,id):
    global id_loaded
    global texture_IMG_id
    filename =   msd.images_path +"/"+ chunk.cameras[id].label+".JPG" 
    print(f"loading {chunk.cameras[id].label}.JPG")
    glDeleteTextures(1, [texture_IMG_id])
    texture_IMG_id,_,__ = texture.load_texture(filename)
    id_loaded = id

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
    texture_id = -1
    w = -1
    h = -1
    if  mesh.has_wedge_tex_coord():
        ms.apply_filter("compute_texcoord_transfer_wedge_to_vertex")
        tcoord = mesh.vertex_tex_coord_matrix()
        if mesh.textures():
            texture_dict = mesh.textures()
            texture_name = next(iter(texture_dict.keys()))  # Get the first key    
            texture_name = os.path.join(os.path.dirname(filename), os.path.basename(texture_name))
            texture_id,w,h = texture.load_texture(texture_name)
        else:
            print("Mesh has wedge texture coordinates but no textures found. Resorting to default texture.")
            texture_name = os.path.join(os.path.dirname(filename), textures[0])
            texture_id,w,h = texture.load_texture(texture_name)

    vertices = mesh.vertex_matrix()
    faces = mesh.face_matrix()
    vertex_normals = mesh.vertex_normal_matrix()

    vertex_colors = None
    if  mesh.has_vertex_color():
        vertex_colors = mesh.vertex_color_matrix()


    #texture_path = os.path.join(os.path.dirname(filename), os.path.basename(texture_name))
    #imgdata = Image.open(texture_path)
   # maskout.domain_mask =  np.flipud(np.array(imgdata, dtype=np.uint8))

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

    return vertices, faces, vertex_normals, tcoord, vertex_colors, bbox_min,bbox_max,texture_id, w,h

def load_model(mod):
    temp_dir, extracted = zip_utils.extract_paths_to_tempdir(msd.file_path, [mod.mesh_path]+ mod.textures )
    current_dir = os.getcwd()
    os.chdir(temp_dir)

    
    vertices, faces, vertex_normals, tcoord,vertex_colors, bbox_min,bbox_max,texture_id, w,h = load_mesh(mod.mesh_path,mod.textures)
    mod.renderable = renderable(vao=create_buffers(vertices,tcoord,vertex_colors,faces),n_verts=len(vertices),n_faces=len(faces),texture_id=texture_id)
    mod.bbox_min = bbox_min
    mod.bbox_max = bbox_max
    mod.verts = vertices
    mod.normals = vertex_normals
    mod.colors = vertex_colors


    mod.diagonal = glm.length(bbox_min-bbox_max)

    os.chdir("..")
    zip_utils.rmdir_if_exists(temp_dir)
    os.chdir(current_dir)

def clear_projection_samples():#to fix- 
    for sp in lb.sample_points:
        sp.camera_refs = []
        sp.projected_coords = []

def clear_projecting_samples():
    for chunk in msd.chunks:
        for camera in chunk.cameras:
            camera.projecting_samples_ids = []
            camera.projecting_samples_pos = []

def clear_samples():
    lb.sample_points = []
    lb.renderable = None
    for chunk in msd.chunks:
        for camera in chunk.cameras:
            camera.projecting_samples_ids = []
            camera.projecting_samples_pos = []

def confirm_dialog(text):
    global show_confirm
    imgui.set_next_window_size(300, 120)
    with imgui.begin_popup_modal("Confirm", flags=imgui.WINDOW_ALWAYS_AUTO_RESIZE) as popup:
        if popup.opened:
            imgui.text(text)
            imgui.separator()

            # Buttons row
            if imgui.button("Yes", width=120):
                confirm_result = True
                show_confirm = False
                imgui.close_current_popup()

            imgui.same_line()

            if imgui.button("No", width=120):
                confirm_result = False
                show_confirm = False
                imgui.close_current_popup()
    return confirm_result
    

def generate_quadrats(chunk, model, ratio_model_world, quadrat_size):
    lb.quadrats = []
    depth  = compute_camera_depth(msd.chunks[0], 0)

def load_samples_from_ply(ply_file):
    clear_samples()
    ms = pymeshlab.MeshSet()
    ms.load_new_mesh(ply_file)
    mesh = ms.current_mesh()

    vertices = mesh.vertex_matrix()
    vertex_count = len(vertices)
    normals = mesh.vertex_normal_matrix()

    for vi, v in enumerate(vertices):
        n = normals[vi]
        lb.sample_points.append(lb.SamplePoint(glm.vec3(v[0], v[1], v[2]), glm.vec3(n[0], n[1], n[2])))

        copied_count = vi + 1
        if copied_count % 1000 == 0:
            print(f"Copied vertices: {100.0 * copied_count / vertex_count:.1f}%")

    if vertex_count == 0 or vertex_count % 1000 != 0:
        print(f"Copied vertices: 100.0%")

    lb.renderable  = create_buffers_samples(0.01)

def export_point_cloud_to_ply(points, name, include_color=False):
    properties = [
        "property float x",
        "property float y",
        "property float z",
    ]
    if include_color:
        properties.extend((
            "property uchar red",
            "property uchar green",
            "property uchar blue",
        ))

    with open(name, "w", encoding="ascii", newline="\n") as ply_file:
        header = (
            "ply\n"
            "format ascii 1.0\n"
            f"element vertex {len(points)}\n"
            + "\n".join(properties)
            + "\nend_header\n"
        )
        ply_file.write(header)
        for item in points:
            point = item.position if include_color else item
            line = f"{float(point.x)} {float(point.y)} {float(point.z)}"
            if include_color:
                color = (
                    lb.labels[item.label].color[:3]
                    if item.label is not None
                    else (255, 255, 255)
                )
                line += f" {int(color[0])} {int(color[1])} {int(color[2])}"
            ply_file.write(line + "\n")

def generate_samples(chunk, model,ratio_model_world,sampling_radius):
    clear_samples()
    scale_chunk = pow(glm.determinant(chunk_matrix(chunk)),1.0/3.0)

    ratio_model_world /= scale_chunk
    sampling_radius_ms = ratio_model_world *   sampling_radius

    perc_value = sampling_radius_ms*100.0/ model.diagonal

    lb.sampling_radius = sampling_radius_ms *scale_chunk
#    if not confirm_dialog(f"percentage sampling radius is {perc_value:.2f} Are you sure you want to continue?"):
#        return
    
    ms.apply_filter("generate_sampling_poisson_disk", radius= pymeshlab.PercentageValue(perc_value))
    print(f"mn {ms.mesh_number()}")
    ms.set_current_mesh(ms.mesh_number()-1)
    mesh = ms.current_mesh()
    ms.apply_filter("transfer_attributes_per_vertex",sourcemesh=0, targetmesh=1, normaltransfer=True)
    ms.set_current_mesh(0)

    #samples_pos = []
    #samples_normals = []
    for vi,v in enumerate(mesh.vertex_matrix()):
        n = mesh.vertex_normal_matrix()[vi]
        pos_ws = chunk_matrix(chunk)  * glm.vec4(v[0], v[1], v[2], 1.0)
        nor_ws = glm.normalize(chunk_matrix(chunk)  *glm.vec4(n[0], n[1], n[2], 0.0))
        lb.sample_points.append(lb.SamplePoint(glm.vec3(pos_ws), glm.vec3(nor_ws)))
        #samples_pos.append(glm.vec3(pos_ws))
        #samples_normals.append(glm.vec3(nor_ws))

    lb.renderable  = create_buffers_samples(lb.sampling_radius)

def load_models(gen_samples ):
    global msd
    global ms
     
    for chunk in msd.chunks:
        for model in chunk.models:
            load_model(model)

def reset_display_image():
    global mask_zoom
    global mask_xpos
    global mask_ypos
    global mouseX
    global mouseY
    global curr_zoom
    global curr_center
    global is_translating   
    global tra_xstart
    global tra_ystart
    global curr_tra
    global show_mask
    global show_image


    show_mask = False
    show_image = False
    mask_zoom = 1.0
    mask_xpos = W/2
    mask_ypos = H/2
    mouseX = W/2
    mouseY = H/2
    curr_zoom   = 1.0
    curr_center = glm.vec2(0.0, 0.0)
    is_translating  = False   
    tra_xstart  = mouseX 
    tra_ystart = mouseX
    curr_tra = glm.vec2(0.0, 0.0)
    show_mask = False

def set_sensor(shader,sensor,near,far):
    glUniform1i(shader.uni("uMasks"),3)
    glUniform1i(shader.uni("resolution_width"),sensor.resolution["width"])
    glUniform1i(shader.uni("resolution_height"),sensor.resolution["height"])
    glUniform1d(shader.uni("f" ) ,sensor.calibration["f"]) 
    glUniform1d(shader.uni("cx"),sensor.calibration["cx"])
    glUniform1d(shader.uni("cy"),-sensor.calibration["cy"])
    glUniform1d(shader.uni("k1"),sensor.calibration["k1"])
    glUniform1d(shader.uni("k2"),sensor.calibration["k2"])
    glUniform1d(shader.uni("k3"),sensor.calibration["k3"])
    glUniform1d(shader.uni("k4"),sensor.calibration["k4"])
    glUniform1d(shader.uni("p1"),sensor.calibration["p1"])
    glUniform1d(shader.uni("p2"),sensor.calibration["p2"])
    glUniform1d(shader.uni("b1"),sensor.calibration["b1"])
    glUniform1d(shader.uni("b2"),sensor.calibration["b2"])
    glUniform1f(shader.uni("uNear"),near)
    glUniform1f(shader.uni("uFar"),far)
    
   


def draw_xml_node(node):
            flags = 0
            opened = imgui.tree_node(node.tag, flags)

            if opened:
                for k, v in node.attrib.items():
                    imgui.text(f'{k}="{v}"')

                if node.text and node.text.strip():
                    imgui.text(node.text.strip())
                for child in node:
                    draw_xml_node(child)

                imgui.tree_pop()

def draw_xml_modal(root):
    stay_open = True
    imgui.open_popup("XML Viewer")

    if imgui.begin_popup_modal(
        "XML Viewer",
        flags=imgui.WINDOW_ALWAYS_AUTO_RESIZE
    )[0]:

        imgui.text("XML Viewer")
        imgui.separator()

        imgui.begin_child("xml_scroll", 600, 400, True)
        draw_xml_node(root)
        imgui.end_child()

        imgui.separator()

        if imgui.button("Close"):
            imgui.close_current_popup()
            stay_open = False

        imgui.end_popup()
        return stay_open

def  show_xml(metashape_file):
    global metashape_root
    with zipfile.ZipFile(metashape_file, 'r') as zip_ref:
        with zip_ref.open("doc.xml") as file:
        # Parse the XML file
            tree = ET.parse(file)
            metashape_root = tree.getroot()
           # draw_xml_node(metashape_root)
            draw_xml_modal(metashape_root)

checkbox_state = {}

def draw_metashape_structure():

    for chunk in msd.chunks:
        chunk_id = chunk.id
        key = f"chunk{chunk_id}"
        if key not in checkbox_state:
            checkbox_state[key] = chunk.enabled
        _, checkbox_state[key] = imgui.checkbox(key, checkbox_state[key])
        if _:
            chunk.enabled = not chunk.enabled
 
        imgui.same_line()   
        if imgui.tree_node(f"{chunk_id}"):
            # Cameras
            name = f"Cameras ({len(chunk.cameras)})"
            if imgui.tree_node(name):
                for cam in chunk.cameras:
                    key = f"chunk{chunk_id}_camera_{cam.label}"
                    if key not in checkbox_state:
                        checkbox_state[key] = cam.enabled
                    _, checkbox_state[key] = imgui.checkbox(cam.label, checkbox_state[key])
                    if _:
                        cam.enabled = not cam.enabled   
                imgui.tree_pop()

            # Models
            if imgui.tree_node("Models"):
                for model in chunk.models:
                    key = f"chunk{chunk_id}_model_{model.mesh_path}"
                    if key not in checkbox_state:
                        checkbox_state[key] = model.enabled
                    _, checkbox_state[key] = imgui.checkbox(model.mesh_path, checkbox_state[key])
                    if _:
                        model.enabled = not model.enabled   
                imgui.tree_pop()

            imgui.tree_pop()

    # Display the images path
    imgui.text(f"Images Path: {msd.images_path}")
    if imgui.button("Browse##images_folder"):
        folder = filedialog.askdirectory(title="Select Images Folder")
        if folder:
            msd.images_path = folder


def compute_viewport(W, H, sizeX, sizeY):
    """
    Calcola la viewport massima centrata che mantiene
    l'aspect ratio sizeX/sizeY dentro una finestra W x H.

    Ritorna: (x, y, width, height)
    """

    if W <= 0 or H <= 0 or sizeX <= 0 or sizeY <= 0:
        return 0, 0, 0, 0

    window_ratio = W / H
    target_ratio = sizeX / sizeY

    if window_ratio > target_ratio:
        # Finestra più larga del target → bande laterali
        height = H
        width = int(H * target_ratio)
    else:
        # Finestra più alta del target → bande sopra/sotto
        width = W
        height = int(W / target_ratio)

    x = (W - width) // 2
    y = (H - height) // 2

    return x, y, width, height

def window_to_viewport(mx, my):
    """
    Converte una posizione finestra (mx,my)
    nella posizione logica della viewport (0..sizeX, 0..sizeY).

    Ritorna (vx, vy) oppure None se fuori dalla viewport.
    """
    global viewport
    global W
    global H

    vx0, vy0, vw, vh = viewport[0], viewport[1], viewport[2], viewport[3]

    # verifica se il punto è dentro la viewport
    if not (vx0 <= mx < vx0 + vw and vy0 <= my < vy0 + vh):
        return -1,-1

    # coordinate normalizzate nella viewport
    nx = (mx - vx0) / vw
    ny = (my - vy0) / vh

    # coordinate nello spazio logico
    vx = nx * vw
    vy = ny * vh

    return vx, vy
    
def set_view(chunk,mod):
    global viewport
    global user_matrix
    global projection_matrix
    global near
    global far
    clock = pygame.time.Clock()
    viewport =[0,0,W,H]

    cd = chunk.diagonal
    center = chunk.center

    near = cd*0.1
    far  = cd*4.0

    eye = center + glm.vec3(2*cd,0,0)
    user_matrix = glm.lookAt(glm.vec3(eye),glm.vec3(center), glm.vec3(0,0,1))  
    projection_matrix = glm.perspective(glm.radians(45),W/float(H),near,far)  
    tb.set_center_radius(center, cd)

def compute_chunks_bbox(msd):
    for chunk in msd.chunks:
        # compute the bounding box of the chunk
        bmin = glm.vec3(1e10,1e10,1e10)
        bmax = glm.vec3(-1e10,-1e10,-1e10)
        chunk.center = None
        cm = chunk_matrix(chunk) 
        for model in chunk.models:
            bbmin = cm * glm.vec4(glm.vec3(model.bbox_min), 1.0)
            bbmax = cm * glm.vec4(glm.vec3(model.bbox_max), 1.0)
            bmin = glm.min(bmin, glm.vec3(bbmin))
            bmax = glm.max(bmax, glm.vec3(bbmax))

        if bmax.x > bmin.x:
            chunk.center = (bmin + bmax) / 2.0
            chunk.diagonal = glm.length(bmax - bmin)
            continue

        for camera in chunk.cameras:
            cf = glm.transpose(glm.mat4(*camera.transform))
            center = cm * cf[3]
            bmin = glm.min(bmin, glm.vec3(center))
            bmax = glm.max(bmax, glm.vec3(center))

        chunk.center = (bmin + bmax) / 2.0
        chunk.diagonal = glm.length(bmax - bmin)

def compute_occurrences_for_labels():
    for label in lb.labels:
        label.occurrences = 0
        for labelled_sample in lb.sample_points:
            if labelled_sample.label is not None:
                if lb.labels[labelled_sample.label].name == label.name:
                    label.occurrences += 1

def get_sort_key(label, column):
    if column == 3:
        return label.occurrences
    elif column == 0:
        # maybe sort by color brightness
        r, g, b = label.color
        return r*0.3 + g*0.59 + b*0.11
    elif column == 1:
        return label.name.lower()
    elif column == 2:
        return label.group.lower() # or label.group if you have one
    return 0

def draw_labels(selected_index):
    global highlight_cameras
    imgui.begin("Labels")   

    if highlight_cameras:
        # pressed state
        if imgui.button("highlight cameras with selected label: ON"):
            highlight_cameras = False
            reset_highlighted_cameras(msd.chunks[0])
            instance_cameras_color_update(msd.chunks[0])
    else:
        # released state
        imgui.push_style_color(imgui.COLOR_BUTTON,        1.0, 1.0, 1.0, 0.30)
        imgui.push_style_color(imgui.COLOR_BUTTON_HOVERED,1.0, 1.0, 1.0, 0.40)
        imgui.push_style_color(imgui.COLOR_BUTTON_ACTIVE, 1.0, 1.0, 1.0, 0.50)

        if imgui.button("highlight cameras with selected label: OFF"):
            highlight_cameras = True
            highlight_camera_by_label(msd.chunks[0], current_label)
            instance_cameras_color_update(msd.chunks[0])
        imgui.pop_style_color(3)

    if imgui.begin_table(
        "labels_table",
        4,  # number of columns
        imgui.TABLE_BORDERS | imgui.TABLE_ROW_BACKGROUND | imgui.TABLE_RESIZABLE |imgui.TABLE_SORTABLE
    ):
  
        imgui.table_setup_column("Col")
        imgui.table_setup_column("Name")
        imgui.table_setup_column("Group")
        imgui.table_setup_column("N°") 
        imgui.table_headers_row()

        sort_specs = imgui.table_get_sort_specs()
        if sort_specs and sort_specs.specs_count > 0:
            spec = sort_specs.specs[0]   # only single-column sort
            sort_column = spec.column_index
            sort_ascending =   spec.sort_direction == 2   # 0=asc, 1=desc

        
        sorted_indices = sorted(range(len(lb.labels)),key=lambda i:get_sort_key(lb.labels[i], sort_column), reverse=sort_ascending)
        
        for i, ref in enumerate(sorted_indices):
            imgui.table_next_row()
    
            imgui.table_set_column_index(0)
            # --- COLUMN 0: selectable (full row height)
            clicked, _ = imgui.selectable(
                  f"##row{i}",
                selected_index == ref,
                imgui.SELECTABLE_SPAN_ALL_COLUMNS
            )

            if clicked:
                selected_index = ref

            label = lb.labels[ref]

            imgui.same_line()   
            imgui.color_button(
                f"##color{i}",
                label.color[0]/255.0, label.color[1]/255.0, label.color[2]/255.0, 1.0,
                0,
                16, 16
            )

            imgui.table_set_column_index(1)
            imgui.text(label.name)

            imgui.table_set_column_index(2)
            imgui.text(label.group)
        
            imgui.table_set_column_index(3)
            imgui.text(f"{label.occurrences}")

        imgui.end_table()

    imgui.end()
    return selected_index

def instance_cameras_color_update(chunk):

    cameras = chunk.cameras
    prev_vao = glGetIntegerv(GL_VERTEX_ARRAY_BINDING)
    prev_array_buffer = glGetIntegerv(GL_ARRAY_BUFFER_BINDING)
    
    glBindVertexArray(chunk.cameras_renderable.vao )

   # COLOR attribute
    color = []
    for i,cam in enumerate(cameras):
        if chunk.cameras[i].labelling_state == 0:
            col = [ 0.0,0.5,0.8]
        elif chunk.cameras[i].labelling_state == 1:
            col = [ 0.8,0.8,0.0]
        else:
            col = [ 1.0,1.0,1.0]

        if chunk.cameras[i].highlighted:
            col[0] =   1.0
            col[1]/= 4.0
            col[2]/= 4.0

        color.append(col)


    color_array = np.asarray(color, dtype=np.float32).reshape(-1)
    
    glBindBuffer(GL_ARRAY_BUFFER, chunk.cameras_renderable.instance_vbo_1)
    glBufferData(GL_ARRAY_BUFFER, color_array.nbytes, color_array, GL_STATIC_DRAW)

          # Restore GL state
    glBindBuffer(GL_ARRAY_BUFFER, prev_array_buffer)
    glBindVertexArray(prev_vao)

    return 0


def instance_cameras_transforms(chunk):
    cameras = chunk.cameras
    prev_vao = glGetIntegerv(GL_VERTEX_ARRAY_BINDING)
    prev_array_buffer = glGetIntegerv(GL_ARRAY_BUFFER_BINDING)
    
    glBindVertexArray(chunk.cameras_renderable.vao )
    transforms = []

    for i,cam in enumerate(cameras):
        frame = compute_camera_matrix(chunk,i)[1]
        #model = frame*glm.translate(glm.mat4(1), glm.vec3(0,0,1))*glm.scale(glm.mat4(1),glm.vec3(chunk.diagonal*0.002)) *glm.translate(glm.mat4(1), glm.vec3(0,0,-1))
        model = frame* glm.scale(glm.mat4(1),glm.vec3(chunk.diagonal*0.002))  
        model_np = np.array(model.to_list(), dtype=np.float32)
        transforms.append(model_np)

    transforms_array = np.asarray(transforms, dtype=np.float32).reshape(-1)

    chunk.cameras_renderable.instance_vbo_0 = glGenBuffers(1)
    
    glBindBuffer(GL_ARRAY_BUFFER, chunk.cameras_renderable.instance_vbo_0)
    glBufferData(GL_ARRAY_BUFFER, transforms_array.nbytes, transforms_array, GL_STATIC_DRAW)
    
    stride = 64  # 4 vec4 = 64 bytes
    INSTANCE_BASE = 8

    for i in range(4):
        glEnableVertexAttribArray(INSTANCE_BASE + i)
        glVertexAttribPointer(
            INSTANCE_BASE + i, 4, GL_FLOAT, GL_FALSE,
            stride, ctypes.c_void_p(i * 16)
        )
        glVertexAttribDivisor(INSTANCE_BASE + i, 1)


    # COLOR attribute
    color = []
    for i,cam in enumerate(cameras):
        color.append([1,0,0])
    color_array = np.asarray(color, dtype=np.float32).reshape(-1)
    chunk.cameras_renderable.instance_vbo_1 = glGenBuffers(1)
    
    glBindBuffer(GL_ARRAY_BUFFER, chunk.cameras_renderable.instance_vbo_1)
    glBufferData(GL_ARRAY_BUFFER, color_array.nbytes, color_array, GL_STATIC_DRAW)

    glEnableVertexAttribArray(INSTANCE_BASE + 4)
    glVertexAttribPointer(
        INSTANCE_BASE + 4, 3, GL_FLOAT, GL_FALSE,
        12, ctypes.c_void_p(0)
        )
    glVertexAttribDivisor(INSTANCE_BASE + 4, 1)


    # INDEX attribute
    index_array = np.array([i+1 for i in range(len(cameras))], dtype=np.int32)
    chunk.cameras_renderable.instance_vbo_2 = glGenBuffers(1)

    glBindBuffer(GL_ARRAY_BUFFER, chunk.cameras_renderable.instance_vbo_2)
    glBufferData(GL_ARRAY_BUFFER, index_array.nbytes, index_array, GL_STATIC_DRAW)

    glEnableVertexAttribArray(INSTANCE_BASE + 5)
    glVertexAttribIPointer(
        INSTANCE_BASE + 5,  # attribute location
        1,                  # 1 component per vertex
        GL_INT,             # integer type
        0,                  # stride (0 → tightly packed)
        ctypes.c_void_p(0)
    )
    glVertexAttribDivisor(INSTANCE_BASE + 5, 1)


    # Restore GL state
    glBindBuffer(GL_ARRAY_BUFFER, prev_array_buffer)
    glBindVertexArray(prev_vao)

    return 0



def load_and_setup_metashape(selected_file,generate_samples,images_path=None):
        global fbo_camera
        global msd
        msd = metashape_loader.load_psz(selected_file)
        msd.file_path = selected_file
        fbo_camera = fbo.fbo(msd.chunks[0].sensors[0].resolution["width"],msd.chunks[0].sensors[0].resolution["height"])  # will be resized later

        if images_path != None:
            msd.images_path = images_path
        # Check if images exist, if not ask for folder
        for chunk in msd.chunks:
            if len(chunk.cameras) > 0:
                filename =   msd.images_path +"/"+ chunk.cameras[0].label+".JPG" 
                if not os.path.exists(filename):
                    folder = filedialog.askdirectory(title="Select Images Folder")
                    if folder:
                        msd.images_path = folder
                    else:
                        print("No images folder selected. Exiting.")
                        msd = None
                        return False
        load_models(generate_samples)
        compute_chunks_bbox(msd)
        msd.chunks[0].cameras_renderable = renderable(vao=create_buffers_camera(),n_verts=0,n_faces=0,texture_id=-1)
        instance_cameras_transforms(msd.chunks[0])
        instance_cameras_color_update(msd.chunks[0])
        set_view(msd.chunks[0], msd.chunks[0].models[0])
        update_labelling_states_for_all_cameras(msd.chunks[0])
        #project_sample_points_to_cameras(msd.chunks[0]) this takes forever, do it only when needed
        return True

def highlight_camera_by_label(chunk, label):
    for i,sp in enumerate(lb.sample_points):
        if sp.label == label:
            for cam_id in sp.camera_refs:
                if chunk.cameras[cam_id[1]].enabled:
                    chunk.cameras[cam_id[1]].highlighted = True

def reset_highlighted_cameras(chunk):
    for cam in chunk.cameras:
        cam.highlighted = False

                    
def update_labelling_states_for_all_cameras(chunk):
    for camera in chunk.cameras:
        update_labelling_state(camera)

def update_labelling_state(camera):

    n_labels = 0
    for sp_id in camera.projecting_samples_ids:
        sp = lb.sample_points[sp_id]
        if sp.label != None:
            n_labels += 1

    if n_labels == 0:
        camera.labelling_state = 0  # unlabelled
    elif n_labels < len(camera.projecting_samples_ids):
        camera.labelling_state = 1  # partially labelled
    else:
        camera.labelling_state = 2  # fully labelled

def project_sample_points_to_cameras(chunk):
    global curr_camera_depth
    for i in range(len(chunk.cameras)):
    #for i in range(1):
#        if not chunk.cameras[i].samples_projected:
            curr_camera_depth = compute_camera_depth(msd.chunks[0], i)
            project_samples_to_camera(msd.chunks[0], i, lb.sample_points)


import projection_GPU as pg
def project_sample_points_to_cameras_GPU(chunk):
 
    global curr_camera_depth
    for i in range(len(chunk.cameras)):
    #for i in range(1):
#        if not chunk.cameras[i].samples_projected:

            compute_near_far_for_camera(chunk, i, lb.sample_points)
            id_tex_depth = compute_camera_depth_GPU(chunk, i)
            projections = pg.project_samples_GPU(lb.sample_points,chunk.sensors[chunk.cameras[i].sensor_id], compute_camera_matrix(chunk, i)[0], chunk.cameras[i].near, chunk.cameras[i].far, id_tex_depth,i==0)
            valid_projections, source_indices = pg.filter_projected_samples_GPU(projections)

            if i%20 == 0:
                print(f"{i/float(len(chunk.cameras)) * 100:.2f}% completed")

            print(f"camera{i}  projected {len(valid_projections)} samples")
                  
            camera = chunk.cameras[i]
            camera_ref = [chunk.id, i]

            for sample_id, (pix_i, pix_j) in enumerate(valid_projections):
                if pix_i < 0 or pix_j < 0:
                    continue

                sample = lb.sample_points[source_indices[sample_id]]
                if camera_ref in sample.camera_refs:
                    continue

                projected_coord = [int(pix_i), int(pix_j)]
                sample.camera_refs.append(camera_ref.copy())
                sample.projected_coords.append(projected_coord)
                camera.projecting_samples_ids.append(sample_id)
                camera.projecting_samples_pos.append(projected_coord)

            camera.samples_projected = True

def set_viewport(show_image):
    global viewport
    if(show_image):
        _sensor = msd.chunks[0].sensors[msd.chunks[0].cameras[id_camera].sensor_id]
        _x,_y,_sx,_sy = compute_viewport(W,H,_sensor.resolution["width"],_sensor.resolution["height"])
        viewport = [_x,_y,_sx,_sy]
        glViewport(_x,_y,_sx,_sy)               
    else:
        viewport = [0,0,W,H]
        glViewport(0,0,W,H)

def add_data_for_tranining(chunk,export_all):
    cm = chunk_matrix(chunk)
    for sp in lb.sample_points:
        if sp.label != None or export_all:
            sp.cosine = []
            sp.distance = []
            for cam_id in sp.camera_refs:
                cam = chunk.cameras[cam_id[1]]
                p = cm * glm.vec4(sp.position, 1.0)
                n = cm * glm.vec4(sp.normal, 0.0)
                cam_frame = compute_camera_matrix(chunk, cam_id[1])[1]
                cam_o = glm.vec3(cam_frame[3])
                ray = glm.vec3( p )- cam_o
                ray = glm.normalize(ray)
                sp.cosine.append(glm.dot(glm.vec3(n), ray))
                sp.distance.append(glm.length(glm.vec3( p ) - cam_o))


def main():
    global W, H, tb
    global projection_matrix, near, far, user_matrix, viewport
    global vao_frame, vao_camera, vao_fsq, vao_sphere
    global shader0, shader_fsq, shader_clickable, shader_frame, shader_basic
    global texture_IMG_id, show_image, project_image, id_loaded, id_camera, user_camera
    global app_path, quadric, fbo_ids, fbo_camera, curr_camera_depth
    global depth_buffers, updated_samples, metashape_root, msd
    global show_cameras, show_samples, sampling_radius, highlight_cameras
    global highligthed_camera_id, current_label, selected_file, curr_sel_sample_id
    global mask_zoom, mask_xpos, mask_ypos, mouseX, mouseY, curr_zoom, curr_center
    global is_translating, is_selecting
    global start_sel_x, start_sel_y, end_sel_x, end_sel_y
    global tra_xstart, tra_ystart, curr_tra
    global _DEV_MODE_

    glm.silence(4)

    _DEV_MODE_ = False
    near = None
    far = None
    projection_matrix = None
    user_matrix = None
    viewport = None
    tb = None
    vao_frame = None
    vao_camera = None
    vao_fsq = None
    vao_sphere = None
    shader0 = None
    shader_fsq = None
    shader_clickable = None
    shader_frame = None
    shader_basic = None
    app_path = None
    quadric = None
    fbo_ids = None
    fbo_camera = None
    curr_camera_depth = None
    depth_buffers = None
    updated_samples = []
    metashape_root = None
    msd = None
    is_translating = False
    is_selecting = False
    start_sel_x = 0
    start_sel_y = 0
    end_sel_x = 0
    end_sel_y = 0
    id_loaded = -1
    id_camera = 0
    show_image = False
    project_image = False
    user_camera = False
    texture_IMG_id = 0
    current_label = 0
    selected_file = None
    curr_sel_sample_id = -1
    show_cameras = True
    show_samples = True
    sampling_radius = 0.01
    highligthed_camera_id = 0
    highlight_cameras = False
    mask_zoom = 1.0
    curr_zoom = 1.0
    curr_center = glm.vec2(0, 0)
    np.random.seed(42)

    print("Initializing Pygame and OpenGL context...")
    pygame.init()
    print("Pygame initialized.")
    info = pygame.display.Info()
    screen_width = info.current_w
    screen_height = info.current_h
    
    W = int(screen_width*0.8)
    H = int (min(W*0.75, screen_height*0.8))
    mask_xpos = W / 2
    mask_ypos = H / 2
    mouseX = W / 2
    mouseY = H / 2
    tra_xstart = mask_xpos
    tra_ystart = mask_ypos
    curr_tra = glm.vec2(0, 0)
    viewport = [0, 0, W, H]

    screen = pygame.display.set_mode((W, H), pygame.OPENGL|pygame.DOUBLEBUF  |  pygame.RESIZABLE)
    pygame.display.set_caption("BenTag")

    icon = pygame.image.load("labeller.png")
    pygame.display.set_icon(icon)

    renderer = glGetString(GL_RENDERER).decode()
    vendor   = glGetString(GL_VENDOR).decode()
    version  = glGetString(GL_VERSION).decode()

    print("Renderer:", renderer)
    print("Vendor:", vendor)
    print("Version:", version)

    max_compute_texture_units = glGetIntegerv(GL_MAX_COMPUTE_TEXTURE_IMAGE_UNITS)
    print(f"Max compute shader texture image units: {max_compute_texture_units}")

    # Initialize ImGui
    imgui.create_context()
    imgui_renderer = PygameRenderer()

    # Set ImGui's display size to match the window size
    imgui.get_io().display_size = (W,H)  # Ensure valid display size

    glDisable(GL_PROGRAM_POINT_SIZE)

    quadric = gluNewQuadric()

    fbo_ids = fbo.fbo(W,H)
    

    tb = trackball.Trackball()
    tb.reset()
 
    glEnable(GL_DEPTH_TEST)
    
    app_path = os.path.dirname(os.path.abspath(__file__))
    print(f"App path: {app_path}")


    #os.chdir(main_path)
    #vertices, faces, wed_tcoords, bmin,bmax,texture_id,texture_w,texture_h  = load_mesh(mesh_name) 
 

    shader0     = shader(shaders.vertex_shader, shaders.fragment_shader)
    shader_fsq  = shader(shaders.vertex_shader_fsq, shaders.fragment_shader_fsq)
    shader_clickable = shader(shaders.vertex_shader_clickable, shaders.fragment_shader_clickable)
    shader_frame = shader(shaders.vertex_shader_frame, shaders.fragment_shader_frame)
    shader_basic = shader(shaders.vertex_shader_basic, shaders.fragment_shader_basic)

    check_gl_errors()

    vao_camera = create_buffers_camera()
    vao_frame = create_buffers_frame()
    vao_fsq = create_buffers_fsq()
    vao_sphere = create_sphere_vao(16, 32)
    clock = pygame.time.Clock()



    root = Tk()
    root.withdraw()

    metashape_filename  = None
    labels_filename     = None
    project_path        = None
    export_all = False

    need_to_draw_scene = False
    mouse_text = ""
    ratio_model_world = 1.0
    lb.sampling_radius = 0.0

    AUTOSAVE_INTERVAL = 120.0  # seconds
    last_mod = time.time()
     
    print('starting main loop')
     # Main loop
    while True:
        
        now = time.time()

        if now - last_mod >= AUTOSAVE_INTERVAL:
            last_mod = now
            if os.path.exists(f"{metashape_filename}_auto.json"):
                lb.save_labelling(metashape_filename,msd.images_path,labels_filename,[c.labelling_state for c  in msd.chunks[0].cameras],project_path+"_auto.json")
             


        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)

        
        time_delta = clock.tick(60)/1000.0 
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                if os.path.exists(f"{metashape_filename}_auto.json"):
                    os.remove(f"{metashape_filename}_auto.json")

            if event.type == pygame.VIDEORESIZE:
                W, H = event.w, event.h

                # Update OpenGL viewport
                #glViewport(0, 0, W, H)
                set_viewport(show_image)
                if msd != None:
                    projection_matrix = glm.perspective(glm.radians(45),W/float(H),near,far)  

                # Update ImGui
                io = imgui.get_io()
                io.display_size = W, H

            io = imgui.get_io()
            nogui = not io.want_capture_mouse
            imgui_renderer.process_event(event)
            if event.type == pygame.QUIT:
                return
            if event.type == pygame.KEYUP and event.key == pygame.K_ESCAPE:
                user_camera = True 
                show_image = False

                if highlight_cameras == True:
                    reset_highlighted_cameras(msd.chunks[0])
                    highlight_camera_by_label(msd.chunks[0], current_label)
                    instance_cameras_color_update(msd.chunks[0])

                if(lb.sample_points != []):
                    project_updated_samples_to_cameras(msd.chunks[0])
                    update_labelling_state(msd.chunks[0].cameras[id_camera])
                    update_buffers_samples_color()
                    instance_cameras_color_update(msd.chunks[0])
                

            if event.type == pygame.KEYUP and event.key == pygame.K_s:
                keys = pygame.key.get_pressed() 
                if keys[pygame.K_LCTRL]:
                    if msd != None and project_path != None :
                        lb.save_labelling(metashape_filename,msd.images_path,labels_filename,  
                                          [c.labelling_state for c  in msd.chunks[0].cameras],project_path)
                        if os.path.exists(f"{metashape_filename}_auto.json"):
                            os.remove(f"{project_path}_auto.json")

            if (show_image or not user_camera) and event.type == pygame.KEYUP:
                value = id_camera    
                if event.type == pygame.KEYUP and event.key == pygame.K_RIGHT:
                    value +=  1
                if event.type == pygame.KEYUP and event.key == pygame.K_LEFT:
                    value -=  1
                if value != id_camera:
                    if(lb.sample_points != []):
                        project_updated_samples_to_cameras(msd.chunks[0])
                        update_labelling_state(msd.chunks[0].cameras[id_camera])
                        update_buffers_samples_color()
                        instance_cameras_color_update(msd.chunks[0])
                        updated_samples = []

                id_camera = max(0, min(value, msd.chunks[0].cameras.__len__() - 1))
            
            if event.type == pygame.MOUSEMOTION  and not io.want_capture_mouse:
                mouseX, mouseY = event.pos
                
                highligthed_camera_id = -1
                if user_camera and not tb.is_moving():
                        highligthed_camera_id = get_id(mouseX, mouseY)
                
                mouse_text = ""
                if show_image:
                    curr_hov_sample_id = get_selected_sample(chunk,id_camera,*window_to_viewport(mouseX,mouseY))
                    if curr_hov_sample_id != -1:
                        g_i = chunk.cameras[id_camera].projecting_samples_ids[curr_hov_sample_id]
                        hov_label = lb.sample_points[g_i].label
                        if hov_label != None:
                                mouse_text = f"{lb.labels[lb.sample_points[g_i].label].name}\n ID sample: {g_i}\n shift+click to remove label \n ctrl+click to make is current"

                    else:
                        if len(lb.labels) > 0  and current_label < len(lb.labels):
                            mouse_text = f"{lb.labels[current_label].name}"       
                    
                if show_image and is_translating and nogui:
                    mask_xpos = mouseX
                    mask_ypos = mouseY
                else:    
                    if user_camera and nogui: tb.mouse_move(projection_matrix, user_matrix, mouseX, mouseY)

                if show_image and is_selecting:
                    end_sel_x = mouseX
                    end_sel_y = mouseY

            if event.type == pygame.MOUSEWHEEL:
                xoffset, yoffset = event.x, event.y
                if show_image and nogui:
                    mask_zoom = 1.1 if yoffset > 0 else 0.97
                    #if yoffset > 0 :
                    mask_xpos = mouseX 
                    mask_ypos = mouseY

                else:
                    if user_camera and nogui: tb.mouse_scroll(xoffset, yoffset)
            elif event.type == pygame.MOUSEBUTTONDOWN:
                mouseX, mouseY = event.pos
                keys = pygame.key.get_pressed()  # Get the state of all keys
                if event.button == 3 : #right button
                    if show_image:   
                        is_translating = True
                        tra_xstart = mouseX
                        tra_ystart = mouseY
                        mask_xpos =  mouseX
                        mask_ypos =  mouseY
                else:
                    if event.button == 1:#left button
                        if show_image and current_label is not None and current_label< len(lb.labels):
                           curr_sel_sample_id = get_selected_sample(chunk,id_camera,*window_to_viewport(mouseX,mouseY))
                           if curr_sel_sample_id != -1:
                                g_i = chunk.cameras[id_camera].projecting_samples_ids[curr_sel_sample_id]
                                if keys[pygame.K_LSHIFT]:  
                                    if lb.sample_points[g_i].label != None:
                                        lb.labels[lb.sample_points[g_i].label].occurrences -= 1
                                    lb.sample_points[g_i].label = None
                                    lb.sample_points[g_i].from_camera = [-1, -1]
                                else:
                                    if keys[pygame.K_LCTRL]:  
                                        if lb.sample_points[g_i].label != None:
                                            current_label = lb.sample_points[g_i].label
                                    else:
                                        if lb.sample_points[g_i].label != current_label:
                                            lb.sample_points[g_i].label = current_label
                                            lb.sample_points[g_i].from_camera = [0, id_camera]

                                        lb.labels[lb.sample_points[g_i].label].occurrences += 1
                                            
                                        updated_samples.append(g_i)
                           else:
                               start_sel_x = end_sel_x = mouseX
                               start_sel_y = end_sel_y = mouseY
                               is_selecting = True
                               print(f"start selection: {start_sel_x}, {start_sel_y}")

                                #print(f"selected: {curr_sel_sample_id}")
                        else: 
                            if keys[pygame.K_LCTRL]:  
                                cp,depth = clicked(mouseX,mouseY)
                                if depth < 0.99:
                                    if user_camera and nogui: tb.reset_center(cp)   
                            else:
                                if user_camera and nogui: tb.mouse_press(projection_matrix, user_matrix, mouseX, mouseY)
 
            if event.type == pygame.MOUSEBUTTONUP:
                mouseX, mouseY  = event.pos
                if event.button == 1:  # Left mouse button
                    if user_camera and nogui: 
                        tb.mouse_release()
                        new_highligthed_camera_id = get_id(mouseX, mouseY)
                        if highligthed_camera_id >= 1 and new_highligthed_camera_id == highligthed_camera_id:
                            highligthed_camera_id = new_highligthed_camera_id
                            id_camera = int(highligthed_camera_id)-1
                            updated_samples = []
                            user_camera = False
                            show_image = True
                            # pass to image mode
                    else:
                        if is_selecting:
                            is_selecting = False
                            set_selected_samples(msd.chunks[0],keys[pygame.K_LSHIFT])
                            start_sel_x = start_sel_y = end_sel_x = end_sel_y = 0
                            print(f"end selection: {end_sel_x}, {end_sel_y}")
  
                if event.button == 3:  # Right mouse button
                    if show_image:
                            is_translating = False

            if event.type == pygame.KEYDOWN: 
                if event.key == pygame.K_m:
                    user_camera = 1 - user_camera
                 


        imgui.new_frame()

        if  msd != None and not user_camera:
            imgui.set_next_window_position(20, 20, imgui.ONCE)  # fixed position (optional)

            imgui.begin("Camera",False,imgui.WINDOW_NO_TITLE_BAR| imgui.WINDOW_ALWAYS_AUTO_RESIZE)   
            imgui.text(f"Camera {id_camera} of chunk {0}")
            imgui.text(f"Image: {msd.chunks[0].cameras[id_camera].label}")
            changed, checkbox_value = imgui.checkbox(
                    "Show photo",
                    show_image
                )
            if changed:
                need_to_draw_scene = True
                show_image = checkbox_value

            if show_image:
                if id_loaded != id_camera:
                    load_camera_image( msd.chunks[0],id_camera)

#                if msd.chunks[0].cameras[id_camera].projecting_samples_ids == []: #TO FIX
                if not msd.chunks[0].cameras[id_camera].samples_projected: 
                    curr_camera_depth = compute_camera_depth(msd.chunks[0], id_camera)
                    project_samples_to_camera(msd.chunks[0], id_camera, lb.sample_points)

            changed, value = imgui.input_int(
                "Camera ID",
                id_camera,
                step=1,        # + / - button step
                step_fast=10   # Ctrl + click
            )

            if changed:
                # Clamp to interval [min_val, max_val]
                id_camera = max(0, min(value, msd.chunks[0].cameras.__len__() - 1))
    

            imgui.end()

         # Draw the labels window and get the selected label index
        current_label = draw_labels(current_label)
        

        if imgui.begin_main_menu_bar():

            # first menu dropdown
            if imgui.begin_menu('File', True):
                
                clicked_open, _ = imgui.menu_item("Open Project", "", False, True)
                if clicked_open:
                    selected_file = filedialog.askopenfilename(
                        title="Open Project File",
                        filetypes=[
                            ("BenTag file", "*.json"),
                        ]
                    )
                    if selected_file:
                        metashape_filename, images_path,labels_filename, lb.sample_points,labels_occurrences, labelling_states = lb.load_labelling(selected_file)
                        
                        if labels_filename: 
                            if os.path.exists(labels_filename):
                                lb.load_labels(labels_filename) 
                            else:
                                print(f"{labels_filename} not found")

                        for i, label in enumerate(lb.labels):
                             label.occurrences = labels_occurrences[i]

                        #for s in lb.sample_points:
                        #     s.position = s.position-0.3*s.normal
 
                        if load_and_setup_metashape(metashape_filename,False,images_path):
                            user_camera = True
                            show_image = False

                            project_path = selected_file
                        
                            lb.renderable  = create_buffers_samples( lb.sampling_radius)
                            update_buffers_samples_color()

                            if len(labelling_states) == len(msd.chunks[0].cameras):
                                for i, camera in enumerate(msd.chunks[0].cameras):
                                    camera.labelling_state = labelling_states[i]
                                instance_cameras_color_update(msd.chunks[0])

                            fill_projected_samples(msd.chunks[0])
                            compute_occurrences_for_labels()
                        pygame.display.set_caption(f"BenTag ({os.path.basename(selected_file)})")
                        selected_file = None

                clicked_save, _ = imgui.menu_item("Save Project (ctrl+s)", "", False, project_path != None)
                if clicked_save:
                    lb.save_labelling(metashape_filename,msd.images_path,labels_filename,[c.labelling_state for c  in msd.chunks[0].cameras],project_path)
                    if os.path.exists(f"{metashape_filename}_auto.json"):
                        os.remove(f"{metashape_filename}_auto.json")


                clicked_save, _ = imgui.menu_item("Save Project As ...", "", False, metashape_filename != None and labels_filename != None)
                if clicked_save:
                    new_path = filedialog.asksaveasfilename(
                        title="Save project As ...",
                        defaultextension=".json",
                        filetypes=[
                            ("BenTag json", "*.json"),
                            ("All files", "*.*"),
                        ]
                    )
                    if new_path:
                        project_path = new_path
                        lb.save_labelling(metashape_filename,msd.images_path,labels_filename,[c.labelling_state for c  in msd.chunks[0].cameras],project_path)
                
                clicked_export, _ = imgui.menu_item("Export labelling", "", False, metashape_filename != None and labels_filename != None and lb.sample_points != [])
                changed_, export_all = imgui.checkbox("Also exports non labelled ", export_all)
                if clicked_export:
                    labelling_path = filedialog.asksaveasfilename(
                        title="Export labelling As ...",
                        defaultextension=".csv",
                        filetypes=[
                            ("BenTag csv", "*.csv"),
                            ("All files", "*.*"),
                        ],
                    )
                    if labelling_path:
                        add_data_for_tranining(msd.chunks[0], export_all)
                        lb.export_labelling_to_csv(labelling_path, msd, export_all)
                
                clicked_export_colored_cloud, _ = imgui.menu_item(
                    "Export as colored point cloud",
                    "",
                    False,
                    len(lb.sample_points) > 0,
                )
                if clicked_export_colored_cloud:
                    point_cloud_path = filedialog.asksaveasfilename(
                        title="Export colored point cloud as ...",
                        defaultextension=".ply",
                        filetypes=[("PLY files", "*.ply")],
                    )
                    if point_cloud_path:
                        export_point_cloud_to_ply(
                            lb.sample_points,
                            point_cloud_path,
                            include_color=True,
                        )
                        

                imgui.separator() 

                clicked_open, _ = imgui.menu_item("Open Metashape", "", False, True)
                if clicked_open:
                    selected_file = filedialog.askopenfilename(
                        title="Open Metashape file",
                        filetypes=[
                            ("Metashape PSZ", "*.psz"),
                            ("All files", "*.*"),
                        ]
                    )
                    
                    print("Selected:", selected_file)
                    if selected_file:
                        if load_and_setup_metashape(selected_file,True):
                            user_camera = True
                            metashape_filename = selected_file
                        selected_file = None

                 
                clicked_open, _ = imgui.menu_item("Open Labels", "", False, True)
                if clicked_open:
                    selected_file = filedialog.askopenfilename(
                        title="Open Labels file",
                        filetypes=[
                            ("Labels", "*.json"),
                            ("All files", "*.*"),
                        ]
                    )
                    print("Selected:", selected_file)
                    if selected_file:
                        lb.load_labels(selected_file)
                    labels_filename = selected_file
                    selected_file = None
                    
                
                imgui.end_menu()

            if  imgui.begin_menu('data', True):
                if msd is not None:
                    draw_metashape_structure()
                imgui.end_menu()

             
            if  imgui.begin_menu('3D view', True):
                changed, show_cameras = imgui.checkbox("Show cameras ", show_cameras)
                if changed:
                    need_to_draw_scene = True
                if msd is not None:
                    changed, show_samples = imgui.checkbox("Show samples", show_samples)

                    changed, value = imgui.input_int(
                        "Camera ID",
                        id_camera,
                        step=1,        # + / - button step
                        step_fast=10   # Ctrl + click
                    )
                    if changed:
                        # Clamp to interval [min_val, max_val]
                        id_camera = max(0, min(value, msd.chunks[0].cameras.__len__() - 1))

                    if imgui.button(f"Go to camera {id_camera}"):
                            user_camera = False
                            show_image = True
                            updated_samples = []    
                    imgui.text(f"Image: {msd.chunks[0].cameras[id_camera].label}")

                    if imgui.button(f"Highlight camera {id_camera}"):
                        highligthed_camera_id = id_camera + 1
                         

                imgui.end_menu()
             
            if msd is not None and len(msd.chunks) >0 and len(msd.chunks[0].models) >0:

                if  imgui.begin_menu('Sampling', True):

                    changed, ratio_model_world = imgui.input_float(
                        "Ratio model/world",
                        ratio_model_world,
                        step=0.1,
                        step_fast=1.0,
                        format="%.3f"
                    )
                    changed, sampling_radius = imgui.input_float(
                        "sampling_radius in world units",
                        sampling_radius,
                        step=0.1,
                        step_fast=1.0,
                        format="%.3f"
                    )  
                    if imgui.button("Generate Samples"):
                        generate_samples(msd.chunks[0],msd.chunks[0].models[0],ratio_model_world,sampling_radius) 

                    if imgui.button("Load samples from ply"):
                        samples_filename_ply = filedialog.askopenfilename(
                            title="Open samples PLY file",
                            filetypes=[
                                ("PLY files", "*.ply")
                            ]
                        )
                        if samples_filename_ply:
                            clear_projecting_samples()
                            clear_projection_samples()
                            load_samples_from_ply(samples_filename_ply)
                    #if imgui.button("Generate Quadrats"):
                    #    generate_quadrats(msd.chunks[0],msd.chunks[0].models[0],ratio_model_world,sampling_radius) 

                    imgui.separator()                    
                    changed, show_samples = imgui.checkbox("Show samples", show_samples)

                    if _DEV_MODE_:
                        imgui.separator()                    
                        if imgui.button("Update camera colors (DBG)"):                         
                            clear_projecting_samples()
                            clear_projection_samples()
                            project_sample_points_to_cameras(msd.chunks[0])
                            update_labelling_states_for_all_cameras(msd.chunks[0])
                            instance_cameras_color_update(msd.chunks[0])

                        if imgui.button("Update camera colors GPU (DBG)"):                         
                            clear_projecting_samples()
                            clear_projection_samples()
                            project_sample_points_to_cameras_GPU(msd.chunks[0])
                            update_labelling_states_for_all_cameras(msd.chunks[0])
                            instance_cameras_color_update(msd.chunks[0])


                        if imgui.button("Update current camera (DBG)"):
                            clear_projecting_samples()
                            clear_projection_samples()

                            compute_near_far_for_camera(msd.chunks[0], id_camera, lb.sample_points)
                            id_tex_depth = compute_camera_depth_GPU(chunk, id_camera)
                            compute_near_far_for_camera(msd.chunks[0], id_camera, lb.sample_points)
                            view_matrix = compute_camera_matrix(chunk, id_camera)[0]
                            projections = pg.project_samples_GPU(lb.sample_points,chunk.sensors[chunk.cameras[id_camera].sensor_id], view_matrix, chunk.cameras[id_camera].near, chunk.cameras[id_camera].far, id_tex_depth,True)
                            valid_projections, source_indices = pg.filter_projected_samples_GPU(projections)
                            vps = []
                            for sample_id, (pix_i, pix_j) in enumerate(valid_projections):
                                point = lb.sample_points[source_indices[sample_id]].position
                                point_camera = view_matrix * glm.vec4(point, 1.0)
                                vps.append(glm.vec3(point_camera))
                            
                            export_point_cloud_to_ply(
                                vps,
                                f"projected.ply",
                            )
                    imgui.end_menu()

            imgui.end_main_menu_bar()

        if mouse_text != "":    
            mouse_x, mouse_y = imgui.get_mouse_pos()

            imgui.set_next_window_position(mouse_x + 10, mouse_y + 10)  # offset to avoid cursor overlap
            imgui.set_next_window_bg_alpha(0.75)  # optional, semi-transparent

            imgui.begin("mouse_text", False,
                imgui.WINDOW_NO_TITLE_BAR |
                imgui.WINDOW_NO_RESIZE |
                imgui.WINDOW_ALWAYS_AUTO_RESIZE |
                imgui.WINDOW_NO_MOVE |
                imgui.WINDOW_NO_SCROLLBAR |
                imgui.WINDOW_NO_INPUTS)

            imgui.text(mouse_text)
            imgui.end()
 


        check_gl_errors()

        io = imgui.get_io()
        if True or not io.want_capture_mouse or need_to_draw_scene:
            if msd is not None:
                if show_image:
                    display_image(msd.chunks[0],id_camera)
                else:
                    for chunk in msd.chunks:
                        if chunk.enabled:
                            display_chunk(chunk, tb)


        #display(shader0, rend,tb)
        glBindVertexArray( 0 )
        check_gl_errors()


        imgui.render()
        imgui_renderer.render(imgui.get_draw_data())

        # Draw the UI elements
        pygame.display.flip()

        clock = pygame.time.Clock()


if __name__ == '__main__':
    try:
        print("Starting BenTag...")
        main()
    finally:
        pygame.quit()
        
