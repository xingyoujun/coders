import torch
import skimage
import yaml
import numpy as np

def read_params(training_settings_path):
    """Read the settings from the settings.yaml file. These are the settings used during training."""

    with open(training_settings_path, 'rb') as f:
        training_settings = yaml.load(f, Loader=yaml.FullLoader)

    return training_settings

def get_volume_coords(resolution, device):
    """Get 3-dimensional vector (M, N, P) according to the desired resolutions."""
    grid_values = torch.arange(-1, 1, float(1/resolution)).to(device) # e.g. 50 resolution -> 1/50 
    grid = torch.meshgrid(grid_values, grid_values, grid_values)
    
    grid_size_axis = grid_values.shape[0]

    coords = torch.vstack((grid[0].ravel(), grid[1].ravel(), grid[2].ravel())).transpose(1, 0).to(device)

    return coords, grid_size_axis

def predict_sdf(latent, coords, model):

    model.eval()
    with torch.no_grad():
        latent_tile = torch.tile(latent, (coords.shape[0], 1))
        coords_latent = torch.hstack((latent_tile, coords))
        sdf = model(coords_latent)  

    return sdf

def extract_mesh(grad_size_axis, sdf):
    # Extract zero-level set with marching cubes
    grid_sdf = sdf.view(grad_size_axis, grad_size_axis, grad_size_axis).detach().cpu().numpy()
    vertices, faces, normals, _ = skimage.measure.marching_cubes(grid_sdf, level=0.001)

    # Rescale vertices extracted with marching cubes (https://stackoverflow.com/questions/70834443/converting-indices-in-marching-cubes-to-original-x-y-z-space-visualizing-isosu)
    x_max = np.array([1, 1, 1])
    x_min = np.array([-1, -1, -1])
    vertices = vertices * ((x_max-x_min) / grad_size_axis) + x_min

    return vertices, faces