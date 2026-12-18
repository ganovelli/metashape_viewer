import np3d
import numpy as np


def vec3(value=0.0):
    value = np.asarray(value, dtype=np.float32).reshape(-1)
    if value.size == 1:
        return np.full(3, value[0], dtype=np.float32)
    return value[:3].copy()


def vec4(value=0.0):
    value = np.asarray(value, dtype=np.float32).reshape(-1)
    if value.size == 1:
        return np.full(4, value[0], dtype=np.float32)
    if value.size == 3:
        return np.append(value, np.float32(1.0)).astype(np.float32)
    return value[:4].copy()


def normalize(value):
    value = np.asarray(value, dtype=np.float32)
    norm = np.linalg.norm(value)
    return value / norm if norm != 0.0 else np.zeros_like(value)


class Trackball:
    def __init__(self):
        self.is_trackball_rotating = False
        self.is_trackball_translating = False
        self.changed = False
        self.p0 = vec3(0.0)
        self.p1 = vec3(0.0)
        self.rotation_matrix = np3d.identity()
        self.scaling_matrix = np3d.identity()
        self.translation_matrix = np3d.identity()
        self.pan_matrix = np3d.identity()
        self.delta_rotation_matrix = np3d.identity()
        self.old_tb_matrix = np3d.identity()
        self.scaling_factor = 1.0
        self.center = vec3(0.0)
        self.radius = 2.0
        self.reset()

    def reset(self):
        self.scaling_factor = 1.0
        self.scaling_matrix = np3d.identity()
        self.rotation_matrix = np3d.identity()
        self.translation_matrix = np3d.identity()
        self.pan_matrix = np3d.identity()

    def set_center_radius(self, c, r):
        self.old_tb_matrix = self.matrix()
        self.reset()
        self.center = vec3(c)
        self.radius = r
        self.translation_matrix = np3d.translate(self.center[0], self.center[1], self.center[2])

    def reset_center(self,c): 
        delta = self.center - vec3(c)
        self.old_tb_matrix = np3d.translate(delta[0], delta[1], delta[2]) @ self.matrix()
        self.reset()
        self.translation_matrix = np3d.translate(self.center[0], self.center[1], self.center[2])


    def viewport_to_ray(self, proj, pX, pY,vp):
        proj_inv = np.linalg.inv(proj)
        p0 = vec4([
            -1.0 + (float(pX) / vp[2]) * 2.0,
            -1.0 + ((vp[3] - float(pY)) / vp[3]) * 2.0,
            -1.0, 1.0
        ])
        p1 = vec4([p0[0], p0[1], 1.0, 1.0])
        p0 = proj_inv @ p0
        p0 = p0 / p0[3]
        p1 = proj_inv @ p1
        p1 = p1 / p1[3]
        d = normalize(p1 - p0)
        return p0, d

    def cursor_sphere_intersection(self, proj, view, xpos, ypos, vp):
        view_frame = np.linalg.inv(view)
        if vp is None:
            raise ValueError("A viewport is required for cursor intersection")
        o, d = self.viewport_to_ray(proj, xpos, ypos, vp)
        o = view_frame @ o
        d = view_frame @ d

        # Simulating ray-sphere intersection
        hit, int_point = self.intersection_ray_sphere(o, d)
        if hit:
            int_point -= self.center
        return hit, int_point

    def cursor_plane_intersection(self, proj, view, xpos, ypos, vp):
        if vp is None:
            raise ValueError("A viewport is required for cursor intersection")

        view_frame = np.linalg.inv(view)
        ray_origin, ray_direction = self.viewport_to_ray(proj, xpos, ypos, vp)
        ray_origin = view_frame @ ray_origin
        ray_direction = view_frame @ ray_direction

        plane_normal = normalize(view_frame[:3, 2])
        denominator = np.dot(plane_normal, ray_direction[:3])
        if abs(denominator) < 1e-8:
            return False, vec3(0.0)

        distance = np.dot(plane_normal, self.center - ray_origin[:3]) / denominator
        if distance < 0.0:
            return False, vec3(0.0)

        return True, ray_origin[:3] + distance * ray_direction[:3]

    def intersection_ray_sphere(self, o, d):
        # Ray-sphere intersection logic
        oc = vec3(o) - self.center
        b = 2.0 * np.dot(vec3(d), oc)
        c = np.dot(oc, oc) - self.radius ** 2
        discriminant = b ** 2 - 4 * c
        if discriminant < 0:
            return False, vec3(0.0)
        sqrt_discriminant = np.sqrt(discriminant)
        t1 = (-b - sqrt_discriminant) / 2.0
        t2 = (-b + sqrt_discriminant) / 2.0
        if t1 > 0:
            return True, vec3(o) + t1 * vec3(d)
        else:
            if t2 > 0:
                return True, vec3(o) + t2 * vec3(d)
        return False, vec3(0.0)

    def mouse_move(self, action, proj, view, xpos, ypos, vp):
        if not self.is_trackball_rotating and not self.is_trackball_translating:
            return

        if action == "rotate" and self.is_trackball_rotating:
            hit, self.p1 = self.cursor_sphere_intersection(proj, view, xpos, ypos, vp)
            if hit:
                rotation_vector = np.cross(normalize(self.p0), normalize(self.p1))

                if np.linalg.norm(rotation_vector) > 0.01:
                    alpha = np.arcsin(np.linalg.norm(rotation_vector))
                    delta_rot = np3d.rotate_axis_angle(rotation_vector, alpha)
                    self.delta_rotation_matrix = delta_rot
        elif action == "translate" and self.is_trackball_translating:
            hit, point = self.cursor_plane_intersection(proj, view, xpos, ypos, vp)
            if hit:
                delta = point - self.p0
                self.pan_matrix = (
                    np3d.translate(delta[0], delta[1], delta[2]) @ self.pan_matrix
                )
                self.p0 = point


    def mouse_press(self, action, proj, view, xpos, ypos, vp):
        if action == "rotate":
            hit, int_point = self.cursor_sphere_intersection(proj, view, xpos, ypos, vp)
            if hit:
                self.p0 = int_point
                self.is_trackball_rotating = True
        elif action == "translate":
            hit, int_point = self.cursor_plane_intersection(proj, view, xpos, ypos, vp)
            if hit:
                self.p0 = int_point
                self.is_trackball_translating = True

    def mouse_release(self):
        self.rotation_matrix = self.delta_rotation_matrix @ self.rotation_matrix
        self.delta_rotation_matrix = np3d.identity()
        self.is_trackball_rotating = False
        self.is_trackball_translating = False

    def mouse_wheel(self, xoffset, yoffset):
        self.changed = True
        self.scaling_factor *= 1.1 if yoffset > 0 else 0.9
        self.scaling_matrix = np3d.scale(self.scaling_factor, self.scaling_factor, self.scaling_factor)

    def matrix(self):
        return (
            self.pan_matrix
            @ self.translation_matrix
            @ self.scaling_matrix
            @ self.delta_rotation_matrix
            @ self.rotation_matrix
            @ np.linalg.inv(self.translation_matrix)
            @ self.old_tb_matrix
        )

    def is_moving(self):
        return self.is_trackball_rotating or self.is_trackball_translating

    def is_changed(self):
        if self.changed or self.is_moving():
            self.changed = False
            return True
        return False
