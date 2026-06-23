import pandas as pd
import numpy as np
import scipy as sp
import matplotlib.pyplot as plt
import os
from glob import glob
from tqdm import tqdm #progressbar
tqdm.pandas()

x_width = 2048 # x-dimension of camera in pixels
y_height = 1152 # y-dimension of camera in pixels
bin_fact = 1 # binning factor
scale_factor = (x_width//bin_fact)/8 # scale factor when converting from DEGRAD's coordinates to the camera's
conversion_factor = 80/x_width # conversion factor between pixels and mm
shiftx = x_width//bin_fact//2 # distance to shift coordinates in x when converting from DEGRAD's coordinates to the camera's
shifty = y_height//bin_fact//2 # distance to shift coordinates in y when converting from DEGRAD's coordinates to the camera's

def create_image(x,y,q,bin_factor, x_range, y_range):
    """
    Given charge coordinates, intensity, binning factor, and image dimensions create a log-scaled image

    Parameters
    ----------
    x : array_like
        The x-coordinates of the charge distribution
    y : array_like
        The y-coordinates of the charge distribution
    q : array_like
        The intensity of each charge coordinate
    bin_factor : int
        The number of pixels averaged over
    x_range : int
        x-dimension of image
    y_range : int
        y_dimension of image

    Returns
    -------
    np.log10(im + 1) : array_like
        Log-scaled image in the form of a 2d-histogram
    """
    im = np.histogram2d(x=x,y=y,weights=q,
                   bins=(x_range//bin_factor,y_range//bin_factor),
                        range=((0,x_range),(0,y_range)))[0].T #transpose makes x and y as they should be
    return np.log10(im + 1)

def create_vector(point1, point2):
    """
    Create a unit vector from point1 to point2

    Parameters
    ----------
    point1 : array_like
        The x,y coordinates of the first point
    point2 : array_like
        The x,y coordinates of the second point

    Returns
    -------
    vec : array_like
        Unit vector
    """    
    v = (point2[0] - point1[0], point2[1] - point1[1])
    mag = np.sqrt((point2[0] - point1[0])**2 + (point2[1] - point1[1])**2)
    vec = v/mag
    return vec

def calc_angle(vec1, vec2):
    """
    Calculate angle between 2 vectors

    Parameters
    ----------
    vec1 : array_like
        First vector
    vec2 : array_like
        Second vector

    Returns
    -------
    cos_theta : float
        cos(theta) 
    theta : float
        Angle between vec1 and vec2 restricted between 0 and 90 degrees
    """
    dot_prod = np.dot(vec1,vec2)
    vec1_mag = np.linalg.norm(vec1)
    vec2_mag = np.linalg.norm(vec2)
    cos_theta = dot_prod/(vec1_mag*vec2_mag)
    theta = np.arccos(np.abs(cos_theta))
    return cos_theta, theta

def poly_model(x_data, y_data, degree):
    """
    Fit data with a polynomial of specified degree

    Parameters
    ----------
    x_data : array_like
        x-coordinates to be fit
    y_data : array_like
        y-coordinates to be fit
    degree : int
        Degree of polynomial to be fit

    Returns
    -------
    x_fit : array_like
        The x-coordinates of the polynomial fit
    y_fit : array_like
        The y-coordinates of the polynomial fit
    p : numpy.poly1d
        The polynomial object
    """    
    x_fit = np.linspace(min(x_data), max(x_data), len(x_data))
    z = np.polyfit(x_data, y_data, degree)
    p = np.poly1d(z)
    y_fit = p(x_fit)
    return x_fit, y_fit, p

def epsilon_radius_method(epsilon,x_track,y_track,vertex,truth=False):
    """
    Fit a line to all points within a radius epsilon and determine a direction based on the minimum distance between the coordinates 
    and the intersections between the fit and the epsilon radius circle.

    Parameters
    ----------
    epsilon : float
        Radius of circle
    x_track : array_like
        x-coordinates of track
    y_track : array_like
        y-coordinates of track
    vertex : array_like
        Predicted or truth vertex to be used as center of circle
    truth : bool, optional
        If using the truth track exclude the first point because it is the vertex, by default False

    Returns
    -------
    dir : array_like
        Direction vector of track within the epsilon radius
    """    
    if truth:
        x_coords = x_track[1:]
        y_coords = y_track[1:]
    else:
        x_coords = x_track
        y_coords = y_track
    coords = np.vstack([x_coords,y_coords]).T
    in_radius= [np.linalg.norm(vertex-coords,axis=1) < epsilon][0]
    coords_in_rad = np.vstack((x_coords[in_radius],y_coords[in_radius])).T
    try:
        x_fit,y_fit,p = poly_model(x_coords[in_radius],y_coords[in_radius],1)
        circle_vec = create_vector([x_fit[0],y_fit[0]],[x_fit[-1],y_fit[-1]])
        circle_points = np.array([vertex+circle_vec*epsilon,vertex+circle_vec*-epsilon])
        dists = sp.spatial.distance.cdist(circle_points,coords_in_rad)
        if dists[0].min() < dists[1].min():
            dir = create_vector(vertex,circle_points[0])
        else:
            dir = create_vector(vertex,circle_points[1])
    except:
        dir = create_vector(vertex,[x_coords[-1],y_coords[-1]])
    return dir

def check_epsilon(df,x_coords,y_coords,vertex,energy_bins,epsilon_range):
    """
    Calculate angular resolution for all epsilon values at each energy

    Parameters
    ----------
    df : DataFrame
        Dataframe with coordinates, vertex, and energies
    x_coords : string
        Name of column that contains the x-coordinates
    y_coords : string
        Name of column that contains the y-coordinates
    vertex : string
        Name of column that contains the vertex
    energy_bins : array_like
        List of strings for querying each energy
    epsilon_range : array_like
        Range of epsilon values to be tested

    Returns
    -------
    epsilon_res_dict : dict
        Dictionary of dataframes, keys are the epsilon values
    """    
    epsilon_res_dict = {}
    for energy in tqdm(energy_bins):
        tmp = df.query(energy).sample(1000)
        notna = tmp[x_coords].notna()
        epsilon_res_dict[energy] = []
        for epsilon in epsilon_range:
            epsilon_res_dict[energy].append(tmp[notna].apply(lambda x: calc_angle(epsilon_radius_method(epsilon,x[x_coords],x[y_coords],x[vertex]),x.truth_dir_2d),axis=1))
    return epsilon_res_dict

def find_optimal_epsilon(ang_res_dict,epsilon_range):
    """
    Find the minimum median angular resolution for all epsilon values at each energy, takes in dictionary from check_epsilon()

    Parameters
    ----------
    ang_res_dict : dict
        Dictionary of dataframes that where the angular resolution of the epsilon direction has been calculated
    epsilon_range : array_like
        Range of epsilon values to be tested

    Returns
    -------
    median_min_epsilon : array_like
        The epsilon values that gave the minimum median angular resolution
    """    
    # mean_angles_dict = {}
    median_angle_dict = {}
    for key in tqdm(ang_res_dict.keys()):
        # mean_angles_dict[key] = []
        median_angle_dict[key] = []
        for idx in range(len(ang_res_dict[key])):
            # mean_angles_dict[key].append(ang_res_dict[key][idx].apply(lambda x: np.degrees(x[1])).mean())
            median_angle_dict[key].append(ang_res_dict[key][idx].apply(lambda x: np.degrees(x[1])).median())
        # mean_angles_dict[key] = np.array(mean_angles_dict[key])
        median_angle_dict[key] = np.array(median_angle_dict[key])
    # mean_min_epsilon = []
    median_min_epsilon = []
    for key in ang_res_dict.keys():
        # mean_min_epsilon.append(epsilon_range[np.argmin(mean_angles_dict[key])])
        median_min_epsilon.append(epsilon_range[np.argmin(median_angle_dict[key])])
    return median_min_epsilon

def eps_rad_keypoint(epsilon,x_coords,y_coords,vertex,truth_dir):
    """
    Find the second keypoint using a circle of radius epsilon and the correct head-tail direction. If the vertex is the only primary track 
    coordinate within the epsilon radius circle, the second primary track coordinate is used as the second keypoint

    Parameters
    ----------
    epsilon : float
        Radius of circle
    x_coords : array_like
        x-coordinates of the track
    y_coords : array_like
        y-coordinates of the track
    vertex : array_like
        The truth vertex
    truth_dir : array_like
        The truth direction

    Returns
    -------
    keypoints : array_like
        The x- and y-coordinates of the keypoints
    """    
    in_eps = [np.linalg.norm(np.vstack([x_coords,y_coords]).T - vertex,axis=1) < epsilon][0]
    if len(x_coords[in_eps]) > 0:
        x_fit,y_fit,_ = poly_model(x_coords[in_eps],y_coords[in_eps],1)
        circle_vec = create_vector([x_fit[0],y_fit[0]],[x_fit[-1],y_fit[-1]])
        circle_points = np.array([vertex+circle_vec*epsilon,vertex+circle_vec*-epsilon])
        dir1 = create_vector(vertex,circle_points[0])
        dir2 = create_vector(vertex,circle_points[1])
        if np.dot(dir1,truth_dir) > 0:
            keypoint = circle_points[0]
        elif np.dot(dir2,truth_dir) > 0:
            keypoint = circle_points[1]
        else:

            keypoint = [x_coords[0],y_coords[0]]
    else:
        keypoint = [x_coords[0],y_coords[0]]
    return np.array([[vertex[0],keypoint[0]],[vertex[1],keypoint[1]]])

def get_eps_keypoints(df,epsilon_values,x_coords,y_coords,vertex,truth_dir,column1,column2,energy_bins):
    """
    Get the second keypoint for all tracks using the optimal epsilon for each energy

    Parameters
    ----------
    df : Dataframe
        Dataframe with coordinates, vertex, truth direction, and energies 
    epsilon_values : array_like
        Optimal epsilon values for each energy
    x_coords : string
        Name of column that contains the x-coordinates
    y_coords : string
        Name of column that contains the y-coordinates
    vertex : string
        Name of column that contains the vertex
    truth_dir : string
        Name of column that contains the truth direction
    column1 : string
        Output column name for the x-coordinates of the keypoints
    column2 : string
        Output column name for the y-coordinates of the keypoints
    energy_bins : array_like
        List of strings for querying each energy

    Returns
    -------
    df : Dataframe
        The input dataframe with added columns for the epsilon keypoints
    """    
    df_kypnt_list = []
    for i,energy in tqdm(enumerate(energy_bins)):
        tmp = df.query(energy)
        notna = tmp[x_coords].notna()
        tmp[column1] = tmp[notna].apply(lambda x: eps_rad_keypoint(epsilon_values[i],x[x_coords][1:],x[y_coords][1:],x[vertex],x[truth_dir])[0],axis=1)
        tmp[column2] = tmp[notna].apply(lambda x: eps_rad_keypoint(epsilon_values[i],x[x_coords][1:],x[y_coords][1:],x[vertex],x[truth_dir])[1],axis=1)
        df_kypnt_list.append(tmp)
    df = pd.concat(df_kypnt_list)
    return df

def create_indices(df,pathname):
    """
    Split and save the dataframe indices for training, testing, and validation

    Parameters
    ----------
    df : Dataframe
        Dataframe containing event information
    pathname : string
        Path to directory to save the indices of the subsets

    Returns
    -------
    train_idx : array_like
        Array of indices for training split
    test_idx : array_like
        Array of indices for testing split
    validate_idx : array_like
        Array of indices for validation split
    """    
    train_idx, validate_idx, test_idx = np.split(df.sample(frac=1).index,[int(len(df)*0.8), int(len(df)*0.9)])
    train_idx.to_frame().to_csv(os.path.join(pathname,'train_idx.csv'), ',')
    test_idx.to_frame().to_csv(os.path.join(pathname,'test_idx.csv'), ',')
    validate_idx.to_frame().to_csv(os.path.join(pathname,'validate_idx.csv'), ',')
    return train_idx, test_idx, validate_idx

def save_ims(x,y,q,bin_factor,x_range,y_range,filepath):
    """
    Create and save a single image then remove it from working memory

    Parameters
    ----------
    x : array_like
        The x-coordinates of the charge distribution
    y : array_like
        The y-coordinates of the charge distribution
    q : array_like
        The intensity of each charge coordinate
    bin_factor : int
        The number of pixels averaged over
    x_range : int
        x-dimension of image
    y_range : int
        y-dimension of image
    filepath : string
        Path to directory where images are to be saved
    """    
    im = create_image(x,y,q,bin_factor, x_range, y_range)
    plt.imsave(filepath, im, cmap='jet')
    del im

def df_to_image(df, pathnames, train_idx, test_idx, validate_idx, x_width, y_height):
    """
    Save image files to train, test, and validation directories

    Parameters
    ----------
    df : Dataframe
        Dataframe containing image information. The names of the colums containing the x and y-coordinates of the charge distribution 
        must be xcam and ycam. The name of the column containing the intensity of each charge coordinate must be qcam.
    pathnames : array_like
        Array of pathnames to train, test, and validation directories
    train_idx : array_like
        Indices of training split
    test_idx : array_like
        Indices of testing split
    validate_idx : array_like
        Indices of validation split
    x_width : int
        x-dimension of image
    y_height : int
        y-dimension of image
    """    
    im_train = df.loc[train_idx]
    im_test = df.loc[test_idx]
    im_valid = df.loc[validate_idx]

    im_train.progress_apply(lambda x: save_ims(x.xcam,x.ycam,x.qcam,1,x_width,y_height,os.path.join(pathnames[0],f'{x.name}.png')),axis=1)

    im_valid.progress_apply(lambda x: save_ims(x.xcam,x.ycam,x.qcam,1,x_width,y_height,os.path.join(pathnames[1],f'{x.name}.png')),axis=1)

    im_test.progress_apply(lambda x: save_ims(x.xcam,x.ycam,x.qcam,1,x_width,y_height,os.path.join(pathnames[2],f'{x.name}.png')),axis=1)

def df_to_text(df, pathnames, train_idx, test_idx, validate_idx):
    """
    Save text files to train, test, and validation directories

    Parameters
    ----------
    df : Dataframe
        Dateframe containing the bounding box and keypoint coordinates ordered as follows:
        'class_index', 'x_box', 'y_box' 'width', 'height', 'x_coords', 'y_coords'
    pathnames : array_like
        Array of pathnames to train, test, and validation directories
    train_idx : array_like
        Indices of training split
    test_idx : array_like
        Indices of testing split
    validate_idx : array_like
        Indices of validation split
    """    
    for coord in range(len(df['x_coords'].loc[0])): # create columns for each x and y coordinate
        df[f'p{str(coord)}x'] = df['x_coords'].apply(lambda x: x[coord])
        df[f'p{str(coord)}y'] = df['y_coords'].apply(lambda x: x[coord])
    df.drop(['x_coords','y_coords'], axis=1, inplace=True)
    label_train = df.loc[train_idx]
    label_test = df.loc[test_idx]
    label_validate = df.loc[validate_idx]

    label_train.progress_apply(lambda x: x.to_frame().T.to_csv(os.path.join(pathnames[0],f'{x.name}.txt'),' ',index=False,header=False),axis=1)

    label_validate.progress_apply(lambda x: x.to_frame().T.to_csv(os.path.join(pathnames[1],f'{x.name}.txt'),' ',index=False,header=False),axis=1)

    label_test.progress_apply(lambda x: x.to_frame().T.to_csv(os.path.join(pathnames[2],f'{x.name}.txt'),' ',index=False,header=False),axis=1)

def df_to_image_eval(df, pathname, x_width, y_height):
    """
    Save images to single directory, for evaluation

    Parameters
    ----------
    df : Dataframe
        Dataframe containing image information. The names of the colums containing the x and y-coordinates of the charge distribution 
        must be xcam and ycam. The name of the column containing the intensity of each charge coordinate must be qcam.
    pathname : string
        Pathname to directory
    x_width : int
        x-dimension of image
    y_height : int
        y-dimension of image
    """    
    df.progress_apply(lambda x: save_ims(x.xcam,x.ycam,x.qcam,bin_fact,x_width,y_height,os.path.join(pathname,f'{x.name}.png')),axis=1)

def read_in_df(filepath):
    """
    Read in a segmented dataframe

    Parameters
    ----------
    filepath : string
        Pathname to directory containing dataframe, if there are many files contained in that directory include the beginning of dataframe's 
        file name

    Returns
    -------
    df : Dataframe
        Concatenated dataframe
    """    
    dffilelist = []
    for name in glob(filepath):
        dffilelist.append(name)
    dffilelist.sort(key=lambda f: int(''.join(filter(str.isdigit, f))))
    df_list = []
    for file in tqdm(dffilelist):
        df_list.append(pd.read_feather(file))
    df = pd.concat(df_list)
    return df

def main(training = True, eps_coords = True, epsilon_saved = True, saved_indices = True):
    """
    Main function, go through and check or change all filepaths

    Parameters
    ----------
    training : bool, optional
        True if saving files for training YOLO, by default True
    eps_coords : bool, optional
        True if epsilon keypoint coordinates have been saved to dataframe, by default True
    epsilon_saved : bool, optional
        True if optimal epsilon values have been saved but the epsilon keypoint coordinates have not, by default True
    saved_indices : bool, optional
        True if indices have already been generated and saved, by default True
    """    
    if training:
        print('training')
        df = pd.read_feather('/media/volume/model_data_2/yolo/5-15kev_isotropic/datasets/isotropic_processed.feather')
        if not eps_coords:
            print('epsilon keypoints not saved')
            # if epsilon keypoints have not been saved to dataframe
            if epsilon_saved:
                print('optimal epsilon values saved')
                # if optimal epsilon values have been saved, find second keypint and save
                epsilon_df = pd.read_feather('/media/volume/evaluation_data/evaluation/epsilon_df.feather')
                df = get_eps_keypoints(df,epsilon_df['df_isotropic'],'x_in_cam','y_in_cam','vertex','truth_dir_2d','eps_x_coords','eps_y_coords',energy_bins)
                df.to_feather('/media/volume/model_data_2/yolo/5-15kev_isotropic/datasets/isotropic_processed.feather')
            else:
                print('finding optimal epsilon values')
                # if epsilon values have not been saved
                # determine epsilon that optimizes angular resolution for each energy
                epsilon_range = np.linspace(0,6/conversion_factor,100)
                energy_bins = ['truthE <= 6']
                energy_splits = np.arange(int(df['truthE'].min())+1,int(df['truthE'].max()))
                for i in range(len(energy_splits)-1):
                    energy_bins.append(f'{energy_splits[i]} < truthE <= {energy_splits[i+1]}')
                energy_bins.append('14 < truthE')
                ang_res = check_epsilon(df,'x_in_cam','y_in_cam','vertex',energy_bins,epsilon_range)
                _,_,_,median_min_epsilon = find_optimal_epsilon(ang_res,epsilon_range)
                # save epsilon values and keypoints
                epsilon_df = pd.DataFrame.from_dict({'df_isotropic':median_min_epsilon})
                epsilon_df.to_feather('/media/volume/evaluation_data/evaluation/epsilon_df.feather')
                df = get_eps_keypoints(df,median_min_epsilon,'x_in_cam','y_in_cam','vertex','truth_dir_2d','eps_x_coords','eps_y_coords',energy_bins)
                df.to_feather('/media/volume/model_data_2/yolo/5-15kev_isotropic/datasets/isotropic_processed.feather')
        # transform coordinates to camera frame and extract keypoints
        tmp_df = df[['xcam', 'ycam', 'eps_x_coords', 'eps_y_coords']].copy()
        tmp_df['width'] = tmp_df['xcam'].apply(lambda x: (x.max() - x.min())/x_width)
        tmp_df['height'] = tmp_df['ycam'].apply(lambda y: ((y.max() - y.min())/y_height))
        tmp_df['x_box'] = tmp_df['xcam'].apply(lambda x: ((x.min() + x.max())/2)/x_width)
        tmp_df['y_box'] = tmp_df['ycam'].apply(lambda y: ((y.min() + y.max())/2)/y_height)
        tmp_df['x_coords'] = tmp_df['eps_x_coords'].apply(lambda x: x/x_width)
        tmp_df['y_coords'] = tmp_df['eps_y_coords'].apply(lambda y: y/y_height)
        tmp_df['class_index'] = 0
        save_df = tmp_df[['class_index','x_box','y_box', 'width', 'height','x_coords','y_coords']] # order dataframe for YOLO input
        if saved_indices:
            print('train, test, and validate indices saved')
            # if train, test, and validation indices have not been saved
            train_idx = pd.read_csv('/media/volume/model_data_2/yolo/5-15kev_isotropic/datasets/train_idx.csv').to_numpy().flatten()
            test_idx = pd.read_csv('/media/volume/model_data_2/yolo/5-15kev_isotropic/datasets/test_idx.csv').to_numpy().flatten()
            valid_idx = pd.read_csv('/media/volume/model_data_2/yolo/5-15kev_isotropic/datasets/validate_idx.csv').to_numpy().flatten()
        else:
            print('saving train, test, and validate indices')
            # generate indices and save
            pathname = '/media/volume/model_data_2/yolo/5-15kev_isotropic/datasets'
            train_idx, test_idx, valid_idx = create_indices(save_df,pathname)
        # save image and text files
        pathnames = ['/media/volume/model_data/5-15kev_isotropic/datasets/train',
                    '/media/volume/model_data/5-15kev_isotropic/datasets/validate',
                    '/media/volume/model_data/5-15kev_isotropic/datasets/test']
        df_to_text(save_df, pathnames, train_idx, test_idx, valid_idx)
        df_to_image(df, pathnames, train_idx, test_idx, valid_idx, x_width, y_height)
    else:
        print('saving images for evaluation')
        # for evaluation
        df = read_in_df('/media/volume/model_data_2/datasets/monodirectional_processed*')
        df.sort_index(axis=0,inplace=True)
        df_to_image_eval(df, '/media/volume/model_data_2/yolo/datasets/monodirectional_evaluate', x_width, y_height)
        
if __name__ == '__main__':
    main(training=False)