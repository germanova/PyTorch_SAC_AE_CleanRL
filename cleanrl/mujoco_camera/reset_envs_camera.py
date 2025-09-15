import xml.etree.ElementTree as ET
import importlib.resources as pkg_resources
from gymnasium.envs import mujoco


def get_camera(xml_path: str):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    camera = root.find(".//camera[@name='track']")
    return camera, tree


def get_xml_path():
    path_to_env = str(pkg_resources.files(mujoco)) + '\\assets\\'
    return path_to_env


def reset_mujoco_cameras():
    '''
    Reset the mujoco cameras of the environments to the default parameters
    '''
    path_to_env = get_xml_path()
    # default values from each MuJoCo env
    xml_names = {'half_cheetah.xml': {'pos': '0 -3 0.3'},
                 'humanoid.xml': {'pos': '0 -4 0'},
                 'hopper.xml': {'pos': '0 -3 1'},
                 'walker2d.xml': {'pos': '0 -3 1'},
                 'ant.xml': {'pos': '0 -3 0.3'}}

    for xml_file in xml_names:
        path_xml = path_to_env + xml_file
        camera, tree = get_camera(path_xml)
        if camera is not None:
            # Change the value of an attribute
            if 'fovy' in camera.attrib:
                del camera.attrib['fovy']
            camera.set('pos', xml_names[xml_file]['pos'])

        tree.write(path_xml)

    print('Envs camera to default parameters')
