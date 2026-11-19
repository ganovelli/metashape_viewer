import metashape_loader as ml
import csv
import json
import glm
import os

class Label:
    def __init__(self, name, color, group):
        self.color = color
        self.name = name
        self.group = group
        self.occurrences = 0 # number of times this label has been assigned/removed
        self.sample_points_ref = [] # reference to 


class SamplePoint:
    def __init__(self, position,normal):
        self.position = position
        self.normal = normal
        self.camera_refs = []       #which camera and which image coordinates this sample point is projected to
        self.projected_coords = []
        self.cosine = []
        self.distance = []

        self.label = None  # Instance of Label or None
        self.from_camera = [-1, -1]  # [chunk_index, camera_index] or [-1, -1] if not assigned



def load_labels(json_path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

        labels_array = data.get("Labels", [])

        for label in labels_array:
            name = label.get("name")
            fill = label.get("fill")
            group = label.get("group", "ungrouped")
            labels.append(Label(name,fill,group))

def save_labelling(metashape_path, images_path,labels_path,labelling_states,output_path):

    output_dir = os.path.dirname(output_path)
    if os.path.isabs(metashape_path):
        metashape_path = os.path.relpath(metashape_path, start=output_dir)
    if os.path.isabs(images_path):
        images_path = os.path.relpath(images_path, start=output_dir)
    if os.path.isabs(labels_path):
        labels_path = os.path.relpath(labels_path, start=output_dir)

    global labels
    global sample_points
    global sampling_radius
    data = {
        "metashape_path": metashape_path,
        "images_path": images_path,
        "labels_path"   : labels_path,
        "sampling_radius": sampling_radius,
        "sample_points": [],
        "label_occurrences": [label.occurrences for label in labels],
        "labelling_states": labelling_states
        }
    for sp in sample_points:
        entry = {
            "position": [float(sp.position.x),
                         float(sp.position.y),
                         float(sp.position.z)],
            "normals": [float(sp.normal.x),
                         float(sp.normal.y),
                         float(sp.normal.z)],

            "camera_refs": [
                [int(a), int(b)] for a, b in sp.camera_refs
            ],

            "projected_coords": [
                [int(x), int(y)] for x, y in sp.projected_coords
            ],

            "label": int(sp.label) if sp.label is not None else -1,
            "from_camera": [int(sp.from_camera[0]), int(sp.from_camera[1])]
        }

        data["sample_points"].append(entry)

  
        

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

def load_labelling(input_path):
    """
    Loads labelling data from JSON and reconstructs SamplePoint objects.

    Returns:
        metashape_path (str)
        labels_path (str)
        sample_points (list[SamplePoint])
    """
    global sampling_radius

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    dirname = os.path.dirname(input_path)
    
    metashape_path = data.get("metashape_path")
    if metashape_path:
        metashape_path = os.path.abspath(os.path.join(dirname, metashape_path))
    
    images_path = data.get("images_path")
    if images_path:
        images_path = os.path.abspath(os.path.join(dirname, images_path))
    
    labels_path = data.get("labels_path")
    if labels_path:
        labels_path = os.path.abspath(os.path.join(dirname, labels_path))

    sampling_radius = data.get("sampling_radius", 0.01)


    for entry in data.get("sample_points", []):
        # Position
        pos = entry["position"]
        # Normal
        nor = entry["normals"]

        sp = SamplePoint(glm.vec3(pos[0], pos[1], pos[2]), glm.vec3(nor[0], nor[1], nor[2]))

        # Camera refs
        sp.camera_refs = [
            [int(a), int(b)] for a, b in entry.get("camera_refs", [])
        ]

        # Projected coords
        sp.projected_coords = [
            [int(x), int(y)] for x, y in entry.get("projected_coords", [])
        ]

        # Label
        label = entry.get("label", -1)
        sp.label = None if label == -1 else int(label)

        # From camera
        sp.from_camera = [
            int(x) for x in entry.get("from_camera", [-1, -1])
        ]

        sample_points.append(sp)

    labels_occurrences = data.get("label_occurrences", [])
    
    labelling_states = data.get("labelling_states", [])

    return metashape_path, images_path,labels_path, sample_points, labels_occurrences, labelling_states


def load_classification_csv(csv_path):
    """Load classification results into sample points using Point_id as index."""
    label_indices = {label.name.casefold(): index for index, label in enumerate(labels)}
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as csv_file:
        for csv_row in csv.DictReader(csv_file):
            row = {column.casefold(): value for column, value in csv_row.items()}
            sample = sample_points[int(row["point_id"])]
            sample.label = label_indices[row["class_1"].casefold()]
            sample.flag_conflict = int(row["flag_conflict"])
            sample.flag_to_check = int(row["flag_to_check"])
            for class_column, confidence_column in (
                ("Class_1", "Confidence_1"),
                ("Class_2", "Confidence_2"),
                ("Class_3", "Confidence_3"),
            ):
                index = class_column[-1]
                setattr(
                    sample,
                    f"class_{index}",
                    label_indices[row[class_column.casefold()].casefold()],
                )
                setattr(
                    sample,
                    f"confidence_{index}",
                    float(row[confidence_column.casefold()]),
                )


def export_labelling_to_csv(output_path,msd,export_all):
    global sample_points
    global labels
    try:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write("id, label,Row, Column,cosine,distance,name,\n")
            for i,sp in enumerate(sample_points):
                if sp.label is not None or export_all:
                    if export_all:
                        label_name = labels[sp.label].name if sp.label is not None else "Empty"
                    else:
                        label_name = labels[sp.label].name
                    for ii,pc in enumerate(sp.projected_coords):
                        chunk = msd.chunks[sp.camera_refs[ii][0]]
                        image_name = chunk.cameras[sp.camera_refs[ii][1]].label
                        size_y = chunk.sensors[chunk.cameras[sp.camera_refs[ii][1]].sensor_id].resolution["height"]
                        line = f"{i},{label_name},{pc[0]},{size_y-pc[1]},{sp.cosine[ii]},{sp.distance[ii]},{image_name}.JPG\n"
                        f.write(line)
    except Exception as e:        
        print(f"Error exporting labelling to CSV: {e}")


global sample_points
global sampling_radius
global labels
global quadrats

sample_points = []
labels = []
quadrats = []




