import os
import shutil
from datetime import datetime


def get_project_root():
    """
    Returns the root path of the project, assumed to be one level above the current working directory.

    This function calculates the root directory of the project by joining the current working
    directory with its parent directories. It returns the absolute path of the project root.

    Returns:
        str: The absolute path of the project root directory.
    """
    return os.path.abspath(os.path.join(os.getcwd(), "..", ".."))


def create_directory(dir_name):
    """
    Creates a directory at the given relative path from the project root if it does not already exist.

    This function checks whether the specified directory exists under the project root. If it does
    not exist, it creates the directory.

    Parameters:
        dir_name (str): Relative path of the directory to create from the project root.

    Returns:
        str: The absolute path of the created (or already existing) directory.
    """
    project_root = get_project_root()
    dir_path = os.path.join(project_root, dir_name)
    if not os.path.exists(dir_path):
        os.makedirs(dir_path)

    return dir_path


def erase_file(folder_name: str, file_name: str) -> bool:
    """
    Deletes a specific file in the specified folder under the project root.

    This function checks if the file exists in the specified folder and deletes it.
    If the file does not exist or an error occurs during deletion, the function handles the
    exception and returns False.

    Parameters:
        folder_name (str): The folder where the file is located, relative to the project root.
        file_name (str): The name of the file to delete.

    Returns:
        bool: True if the file was successfully deleted, False if the file does not exist or deletion failed.
    """
    project_root = get_project_root()
    file_path = os.path.join(project_root, folder_name, file_name)

    try:
        os.remove(file_path)
        return True
    except OSError as e:
        print(f"Error while trying to delete the file: {e}")
        return False


def file_exist(folder_name: str, file_name: str) -> bool:
    """
    Checks whether a specific file exists in the specified folder under the project root.

    This function verifies if the specified folder exists, and also checks if the file exists within
    that folder.

    Parameters:
        folder_name (str): The folder where the file is located, relative to the project root.
        file_name (str): The name of the file to check.

    Returns:
        bool: True if the folder and file both exist, False otherwise.
    """
    project_root = get_project_root()
    file_path = os.path.join(project_root, folder_name, file_name)
    folder_path = os.path.dirname(file_path)

    return os.path.isdir(folder_path) and os.path.isfile(file_path)


def get_file_path(folder_name: str, file_name: str) -> str:
    """
    Retrieves the full path of a file in the specified folder under the project root.

    This function returns the absolute path to the file.

    Parameters:
        folder_name (str): The folder where the file is located, relative to the project root.
        file_name (str): The name of the file to retrieve the path for.

    Returns:
        str: The absolute path to the file.
    """
    file_path = ""
    project_root = get_project_root()
    file_path = os.path.join(project_root, folder_name, file_name)

    return file_path


def get_timestamped_directory(base_dir, env_name) -> str:
    """
    Creates a timestamped directory under the given base directory.

    This function generates a new directory name based on the environment name and current timestamp,
    and creates this directory under the specified base directory in the project root. If a directory
    with the same name already exists, it is removed before creating the new one.

    Parameters:
        base_dir (str): Relative path of the base directory from the project root.
        env_name (str): Environment name to include in the directory name.

    Returns:
        str: Full path to the timestamped directory.
    """
    project_root = get_project_root()
    timestamp = datetime.now().strftime('%Y-%m-%d_%H-%M')
    dir_name = f"{env_name}_{timestamp}"
    dir_path = os.path.join(project_root, base_dir, dir_name)
    if os.path.exists(dir_path):
        shutil.rmtree(dir_path)  # Remove if it exists
    os.makedirs(dir_path)
    return dir_path
