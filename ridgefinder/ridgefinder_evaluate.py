import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import scipy as sp
import scipy.interpolate as interpolate
from glob import glob
import os
from tqdm import tqdm
import warnings
tqdm.pandas()
np.set_printoptions(linewidth=150)
warnings.simplefilter('ignore', np.RankWarning)

x_axis = [1,0] # x-axis as a unit vector
y_axis = [0,1] # y-axis as a unit vector
x_width = 2048 # x-dimension of camera in pixels
y_height = 1152 # y-dimension of camera in pixels
bin_fact = 1 # binning factor
scale_factor = (x_width//bin_fact)/8 # scale factor when converting from DEGRAD's coordinates to the camera's
conversion_factor = 80/x_width # conversion factor between pixels and mm
shiftx = x_width//bin_fact//2 # distance to shift coordinates in x when converting from DEGRAD's coordinates to the camera's
shifty = y_height//bin_fact//2 # distance to shift coordinates in y when converting from DEGRAD's coordinates to the camera's

def create_image(x,y,q,bin_factor, x_width, y_height):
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
    im : array_like
        Image in the form of a 2d-histogram
    """
    im = np.histogram2d(x=x,y=y,weights=q,
                   bins=(x_width//bin_factor,y_height//bin_factor),
                        range=((0,x_width),(0,y_height)))[0].T #transpose makes x and y as they should be
    return im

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

def create_vector_angle(theta):
    """
    Create a vector from an angle measured from the positive x-axis

    Parameters
    ----------
    theta : Float
        Angle from the positive x-axis

    Returns
    -------
    vec
        Unit vector with angle theta from the positive x-axis
    """    
    cos = np.cos(theta)
    sin = np.sin(theta)
    vec = [cos,sin]
    mag = np.sqrt(cos**2 + sin**2)
    return vec/mag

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

def initdir_avg(x,y,Bragg,dists, pix = 2, avg=3, show = False, line = False):
    """
    Uses the Bragg curve to determine head/tail relations and then from there
    uses the x,y coordinates of the ridgeline to get initial angular information
    for an Electron Track. This algorithm takes the average of the angles between
    each of the points from 0 to "pix" in the ridge.

    Parameters
    ----------
    x : LIST
        The x coordinates of the ridgeline.
    y : LIST
        The y coordinates of the ridgeline.
    Bragg : LIST
        Bragg curve of the track along the ridgeline.
    pix: INT
        How many pixels to include in finding the initial direction.

    Returns
    -------
    initdir : FLOAT
        Initial angle of the track in radians.

    """
    # Find the peak of the Bragg curve and use this information to determine head/tail
    # peak = np.where(Bragg == max(Bragg))[0][0]
    # xs = np.array(x).astype('float64')
    # ys = np.array(y).astype('float64')
    
    # if peak < len(Bragg)/2:
    # #Init Dir is at the end of the line list, so we reverse it
    #     xs=xs[::-1]
    #     ys=ys[::-1]
    
    # dists = dist_along_curve(new_points,100)
    try:
        left_half = np.where(dists < dists[-1]/2)[0]
        right_half = np.where(dists > dists[-1]/2)[0]
        if sp.integrate.simpson(Bragg[left_half],dists[left_half]) > sp.integrate.simpson(Bragg[right_half],dists[right_half]):
            vertex = np.array([x[-1],y[-1]])
        else:
            vertex = np.array([x[0],y[0]])

        y1 = np.append(y,0)
        x1 = np.append(x,0)

        y2 = np.insert(y,0, 0)
        x2 = np.insert(x,0, 0)
            
        arrowlen = 3
        
        diffx = (x2-x1)[1:len(x2-x1)-1]
        diffy = -(y2-y1)[1:len(y2-y1)-1]
        
        angle = -np.arctan2(diffx,diffy)
        
        initdir = np.mean(angle[pix:pix+avg],dtype=np.float64)

        if show:
            for i in range(len(angle)):
                slope1 = np.tan(angle[i])
                dx = 1/(np.sqrt(1+slope1**2))
                dy = slope1*dx
                plt.arrow(x[i],y[i],2*dx,2*dy,head_width=1, head_length=1,ec='white')
            slope = np.tan(initdir)
            dx = arrowlen/(np.sqrt(1+slope**2))
            dy = slope*dx
            
            plt.arrow(vertex[0],vertex[1],2*dx,2*dy,head_width=2, head_length=2,ec='white',fc="yellow",label = str(i))
            plt.annotate(str(round(angle[0]*180/np.pi,2)),(vertex[0],vertex[1]),color = "white")
            plt.legend()
        
        if line:
            fit = np.polyfit(x[pix:pix+avg],y[pix:pix+avg],1)
            # new_x = np.linspace(x[pix],x[pix+avg])
            vec = np.array([x[pix+avg]-x[pix],fit[0]*x[pix+avg]+fit[1]-(fit[0]*x[pix]+fit[1])])
            vec = vec/np.linalg.norm(vec)
            initdir = np.arccos(calc_angle(vec,x_axis)[0])
    except:
        initdir = 0
        vertex = np.zeros((2,))*-1
    return initdir, vertex

def getspline(x,y,N,ss=0):
    """
    Find a spline fit for the ridge

    Parameters
    ----------
    x : array_like
        x-coordinates of ridge
    y : array_like
        y-coordinates of ridge
    N : int
        Number of points in spline fit
    ss : int, optional
        Spline smoothing condition, will not work if data is non-monotonic, by default 0

    Returns
    -------
    new_points : array_like
        Spline points
    """    
    try:
        ##Find a splinefit of the ridgeline
        # N = len(x)*Nmult
        xx = np.linspace(0, 1, N)
    
        # INCLUDED HERE IS A FIX TO A BUG IN SCIPY
        # see: https://stackoverflow.com/questions/47948453/scipy-interpolate-splprep-error-invalid-inputs
        bad = np.where(np.abs(np.diff(x)) + np.abs(np.diff(y)) == 0.0)

        if len(bad[0]) > 0: # mask bad points

            bad_idxs = np.concatenate([np.array([idx,idx + 1]) for idx in bad]).flatten()
            bad_mask = np.ones(len(x),dtype=bool)
            bad_mask[bad_idxs] = False
            if (np.abs(np.diff(x[bad_mask])) + np.abs(np.diff(y[bad_mask])) == 0.0).any():
                new_bad = np.where(np.abs(np.diff(x[bad_mask])) + np.abs(np.diff(y[bad_mask])) == 0.0)
                new_bad_idxs = np.concatenate([np.array([idx,idx + 1]) for idx in new_bad]).flatten()
                bad_mask[new_bad_idxs] = False

            tck, u = interpolate.splprep([x[bad_mask],y[bad_mask]],s=ss)
        else:
            tck, u = interpolate.splprep([x,y],s=ss)

        # for i in range(len(bad)):
        #     np.delete(x,[bad[i],bad[i]+1])
        #     np.delete(y,[bad[i],bad[i]+1])

        #end of fix

        
        new_points = np.array(interpolate.splev(xx,tck)) ## Spline Interpolated Points
        ##Get the derivative of these point
        der_points = interpolate.splev(xx,tck,der=1)
    except:
        new_points = np.zeros((2,50))*-1
        der_points = np.zeros((2,50))*-1
    return new_points

def make_coord_df(x,y,length):
    """
    Cread a dataframe of ridge coordinates

    Parameters
    ----------
    x : array_like
        List of arrays of x-coordinates from the Ridgefinder
    y : array_like
        List of arrays of y-coordinates from the Ridgefinder
    length : array_like
        Lengths of each ridge

    Returns
    -------
    coord_df : Dataframe
        Dataframe of ridge coordinates and lengths
    """    
    coord_dict = {'x':x,'y':y, 'length':length}
    coord_df = pd.DataFrame(coord_dict)
    return coord_df

def calc_and_fill_dist_mat(points1,points2):
    """
    Calculate the distance matrix between two arrays of points, used to find the Euclidean distances between 
    all beginning and endpoints of ridges
    Parameters
    ----------
    points1 : array_like
        Array of ridge beginning points
    points2 : array_like
        Array of ridge end points

    Returns
    -------
    dist : array_like
        Distance matrix
    """
    dist = sp.spatial.distance_matrix(np.stack(points1),np.stack(points2))
    np.fill_diagonal(dist,dist.max())
    return dist

def find_zero_dists(coord_df):
    """
    Find the indices of ridges that have a 0 distance between their endpoints

    Parameters
    ----------
    coord_df : Dataframe
        Dataframe of ridge coordinates and lengths

    Returns
    -------
    coord_df : Dataframe
        Dataframe of ridge coordinates and lengths
    """    
    coord_df['begin_point'] = coord_df.progress_apply(lambda x: np.array([x.x[0],x.y[0]]),axis=1)
    coord_df['end_point'] = coord_df.progress_apply(lambda x: np.array([x.x[-1],x.y[-1]]),axis=1)
    coord_df['begin_begin_dist'] = list(calc_and_fill_dist_mat(coord_df['begin_point'].values,coord_df['begin_point'].values))
    coord_df['begin_end_dist'] = list(calc_and_fill_dist_mat(coord_df['begin_point'].values,coord_df['end_point'].values))
    coord_df['end_end_dist'] = list(calc_and_fill_dist_mat(coord_df['end_point'].values,coord_df['end_point'].values))
    coord_df['begin_begin_idx'] = coord_df['begin_begin_dist'].progress_apply(lambda x: np.where(x == 0)[0])
    coord_df['begin_end_idx'] = coord_df['begin_end_dist'].progress_apply(lambda x: np.where(x == 0)[0])
    coord_df['end_end_idx'] = coord_df['end_end_dist'].progress_apply(lambda x: np.where(x == 0)[0])
    return coord_df

def remove_ridges(coord_df):
    """
    Determine if 3 ridges share the same endpoint and remove the shortest ridge. The shortest ridge is generally a shortcut to a minima 
    and doesn't represent the event topology.

    Parameters
    ----------
    coord_df : Dataframe
            Dataframe of ridge coordinates and lengths

    Returns
    -------
    coord_df : Dataframe
            Dataframe of ridge coordinates and lengths
    """    
    col_list = ['begin_begin_idx','begin_end_idx','end_end_idx']
    jnct = []
    for col in col_list:
        if coord_df[col].progress_apply(lambda x: len(x) > 1).values.any():
            jnct.append(coord_df[col][coord_df[col].progress_apply(lambda x: len(x) > 1)])
        if coord_df.duplicated([col], False).values.any():
            jnct.append(coord_df[col][coord_df.duplicated([col], False)])
    jnct_idxs = [np.concatenate([series.index.values,np.unique(np.concatenate(series.values))]) for series in jnct]
    rm_idx = np.array([coord_df['length'].loc[jnct].idxmin() for jnct in jnct_idxs])
    coord_df.drop(rm_idx,axis=0,inplace=True)
    return coord_df.reset_index(drop=True)

def remove_ridge_and_find_zero_dist(x,y,length):
    """
    Condenses function calls. Remove non-representative ridges and find distances between ridge endpoints

    Parameters
    ----------
    x : array_like
        List of arrays of x-coordinates from the Ridgefinder
    y : array_like
        List of arrays of y-coordinates from the Ridgefinder
    length : array_like
        Lengths of each ridge

    Returns
    -------
    coord_df : Dataframe
            Dataframe of ridge coordinates and lengths
    """    
    coord_df = make_coord_df(x,y,length)
    coord_df = find_zero_dists(coord_df)
    coord_df = remove_ridges(coord_df)
    return coord_df

def get_zero_idxs(coord_df,col):
    """
    Make array of indices for ridges with a 0 distance between endpoints for one combination of endpoints

    Parameters
    ----------
    coord_df : Dataframe
            Dataframe of ridge coordinates and lengths
    col : string
        Name of column that contains indices of ridges with 0 distance between endpoints

    Returns
    -------
    idx : array_like
        Array of indices of ridges with 0 distance between endpoints
    """    
    if len(coord_df[col][coord_df[col].progress_apply(lambda x: len(x) > 0)]) > 0:
        idx = np.concatenate([np.array([coord_df[col][coord_df[col].progress_apply(lambda x: len(x) > 0)].index.values[0]]),
                              coord_df[col][coord_df[col].progress_apply(lambda x: len(x) > 0)].values[0]])
    else:
        idx = []
    return idx

def make_idx_arr(coord_df):
    """
    Make array of indices for ridges with a 0 distance between endpoints for all combinations of endpoints

    Parameters
    ----------
    coord_df : Dataframe
            Dataframe of ridge coordinates and lengths

    Returns
    -------
    idx_arr : array_like
        Array of arrays of indices of ridges with a 0 distance between endpoints
    """    
    begin_begin_idx = np.unique(get_zero_idxs(coord_df, 'begin_begin_idx'))
    begin_end_idx = np.unique(get_zero_idxs(coord_df, 'begin_end_idx'))
    end_end_idx = np.unique(get_zero_idxs(coord_df, 'end_end_idx'))
    idx_list = [begin_begin_idx,begin_end_idx,end_end_idx]
    idx_arrs = [np.array([idx]) for idx in idx_list if len(idx) != 0]
    if len(idx_arrs) == 0:
        idx_arr = []
    else:
        idx_arr = np.unique(np.concatenate(idx_arrs),axis=0)
    return idx_arr

def concat_conctd_arrs(x,y,idx):
    """
    Concatenate ridges that have a 0 distance between endpoints

    Parameters
    ----------
    x : array_like
        List of arrays of x-coordinates from the Ridgefinder
    y : array_like
        List of arrays of y-coordinates from the Ridgefinder
    idx : array_like
        Array of indices of ridges with a 0 distance between endpoints

    Returns
    -------
    x_arr : array_like
        Concatenated array of x-coordinates
    y_arr : array_like
        Concatenated array of y-coordinates
    """    
    if x[idx[0]][0] == x[idx[1]][0] and y[idx[0]][0] == y[idx[1]][0]:
        x_arr = np.concatenate([x[idx[0]][::-1],x[idx[1]]])
        y_arr = np.concatenate([y[idx[0]][::-1],y[idx[1]]])
    elif x[idx[0]][-1] == x[idx[1]][-1] and y[idx[0]][-1] == y[idx[1]][-1]:
        x_arr = np.concatenate([x[idx[0]],x[idx[1]][::-1]])
        y_arr = np.concatenate([y[idx[0]],y[idx[1]][::-1]])
    elif x[idx[0]][-1] == x[idx[1]][0] and y[idx[0]][-1] == y[idx[1]][0]:
        x_arr = np.concatenate([x[idx[0]],x[idx[1]]])
        y_arr = np.concatenate([y[idx[0]],y[idx[1]]])
    elif x[idx[0]][0] == x[idx[1]][-1] and y[idx[0]][0] == y[idx[1]][-1]:
        x_arr = np.concatenate([x[idx[1]],x[idx[0]]])
        y_arr = np.concatenate([y[idx[1]],y[idx[0]]])
    return x_arr,y_arr

def concat_arrays(coord_df_in):
    """
    Use index arrays to determine which ridges share endpoints and concatenate the coordinate arrays

    Parameters
    ----------
    coord_df_in : Dataframe
            Dataframe of ridge coordinates and lengths

    Returns
    -------
    coord_df : Dataframe
            Dataframe of ridge coordinates and lengths
    """    
    # 
    coord_df = find_zero_dists(coord_df_in)
    try:
        idx_arr = make_idx_arr(coord_df)
        x = []
        y = []
        for arr in idx_arr:
            if len(arr) > 2:
                x.append(concat_conctd_arrs(coord_df['x'],coord_df['y'],arr)[0])
                y.append(concat_conctd_arrs(coord_df['x'],coord_df['y'],arr)[1])
                for idx in arr:
                    coord_df.at[idx,'x'] = np.concatenate(x)
                    coord_df.at[idx,'y'] = np.concatenate(y)
                coord_df.drop(arr[0],inplace=True)
                coord_df = find_zero_dists(coord_df)
    except:
        coord_df = coord_df
    return coord_df

def get_intensity(spline_points,im):
    """
    Sample image intensity at spline points

    Parameters
    ----------
    spline_points : array_like
        x- and y-coordinates of the spline
    im : array_like
        Image as a 2-dimensional array

    Returns
    -------
    im[y_locs,x_locs] : array_like
        Intensity at the spline points
    """    
    y_locs = np.round(spline_points).astype(int)[1]
    x_locs = np.round(spline_points).astype(int)[0]
    return im[y_locs,x_locs]

def dist_along_curve(coords,num_points):
    """
    Calculate the distance between each point along the spline and add to get the distance along the ridge for the bragg curve

    Parameters
    ----------
    coords : array_like
        x- and y-coordinates of the spline
    num_points : int
        Number of points in the spline

    Returns
    -------
    np.array(bragg_dists) : array_like
        Distances between each point along the spline and the first point
    """    
    dist = sp.spatial.distance.pdist(np.round(coords).astype(int).T)
    id = 0
    dists = [0]
    for i in range(num_points-1,0,-1):
        dists.append(dist[id])
        id += i
    bragg_dists = [0]
    for i in range(len(dists)-1):
        bragg_dists.append(dists[i+1]+bragg_dists[i])
    return np.array(bragg_dists)

def get_bragg_area(dists,bragg):
    """
    Get the areas below both halves of the bragg curve

    Parameters
    ----------
    dists : array_like
        Distances between each point along the spline and the first point
    bragg : array_like
        Intensity at the spline points

    Returns
    -------
    np.array([left_area,right_area]) : array_like
        The area under the left and right halves of the bragg curve
    """
    try:
        left_half = np.where(dists < dists[-1]/2)[0]
        right_half = np.where(dists > dists[-1]/2)[0]
        left_area = sp.integrate.simpson(bragg[left_half],dists[left_half])
        right_area = sp.integrate.simpson(bragg[right_half],dists[right_half])
    except:
        left_area = -1
        right_area = -1
    return np.array([left_area,right_area])

def order_coords(coord_df,coords):
    """
    Reverse decreasing coordinates and sort all coordinate lists by their first value

    Parameters
    ----------
    coord_df_in : Dataframe
            Dataframe of ridge coordinates and lengths
    coords : array_like
        List of column names to sort

    Returns
    -------
    sorted_idx : array_like
        Sorted array of ridge indices 
    """    
    decreasing = coord_df[coords[0]].progress_apply(lambda x: len(np.diff(x)[np.diff(x) < 0]) > len(x)/2)
    coord_df.loc[decreasing,coords[0]] = coord_df.loc[decreasing,coords[0]].progress_apply(lambda x: x[::-1])
    coord_df.loc[decreasing,coords[1]] = coord_df.loc[decreasing,coords[1]].progress_apply(lambda x: x[::-1])
    sorted_idx = coord_df[coords[0]].progress_apply(lambda x: x[0]).sort_values().index.values
    return sorted_idx

def check_overlap(coord_df):
    """
    Check if any ridges overlap with the longest ridge in x

    Parameters
    ----------
    coord_df_in : Dataframe
            Dataframe of ridge coordinates and lengths

    Returns
    -------
    overlap : bool
        True if any ridges overlap with the longest ridge in x
    """    
    max_len_idx = coord_df['x'].progress_apply(lambda x: len(x)).idxmax()
    exclude_bool = coord_df.index.isin([max_len_idx])
    min_x = coord_df.loc[max_len_idx]['x'].min()
    max_x = coord_df.loc[max_len_idx]['x'].max()
    if coord_df[~exclude_bool]['x'].progress_apply(lambda x: np.any(min_x < x) and np.any(x < max_x)).values.any():
        overlap = True
    else: 
        overlap = False
    return overlap

def check_extent(coord_df):
    """
    Check if x or y have the greatest extent, and sort the coordinates along that direction

    Parameters
    ----------
    coord_df_in : Dataframe
            Dataframe of ridge coordinates and lengths

    Returns
    -------
    sorted_idx : array_like
        Sorted array of ridge indices 
    """    
    # checks if x or y have the greatest extent, and sorts the coordinates by the one that has the greatest extent
    if np.abs(coord_df['y'].progress_apply(lambda x: x.max()).max()
             - coord_df['y'].progress_apply(lambda x: x.min()).min() # if the y extent is greater than the x extent or there is overlap in x
            ) > np.abs(coord_df['x'].progress_apply(lambda x: x.max()).max()
             - coord_df['x'].progress_apply(lambda x: x.min()).min()
            ) or check_overlap(coord_df):
        coords = ['y','x']
        sorted_idx = order_coords(coord_df,coords)
    else:
        coords = ['x','y']
        sorted_idx = order_coords(coord_df,coords)
    return sorted_idx

def reverse_coords(x,y,vertex):
    """
    If the predicted vertex is at the end of the ridge, reverse the ridge coordinates

    Parameters
    ----------
    x : array_like
        x-coordinates of the ridge
    y : array_like
        y-coordinates of the ridge
    vertex : array_like
        Predicted vertex

    Returns
    -------
    x_out : array_like
        x-coordinates of the ridge
    y_out : array_like
        y-coordinates of the ridge
    """    
    if vertex[0] == x[0] and vertex[1] == y[0]:
        x_out = x
        y_out = y
    else:
        x_out = x[::-1]
        y_out = y[::-1]
    return x_out,y_out

def check_epsilon(df,x_in,y_in,vertex,energy_bins,epsilon_range):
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
        tmp = df.query(energy)[:1000]
        notna = tmp[x_in].notna()
        epsilon_res_dict[energy] = []
        for epsilon in epsilon_range:
            epsilon_res_dict[energy].append(tmp[notna].progress_apply(lambda x: calc_angle(epsilon_radius_method(
                epsilon,x[x_in],x[y_in],x[vertex]),x.truth_dir_2d),axis=1))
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
    median_angle_dict = {}
    for key in tqdm(ang_res_dict.keys()):
        median_angle_dict[key] = []
        for idx in range(len(ang_res_dict[key])):
            median_angle_dict[key].append(ang_res_dict[key][idx].progress_apply(lambda x: np.degrees(x[1])).median())
        median_angle_dict[key] = np.array(median_angle_dict[key])
    median_min_epsilon = []
    for key in ang_res_dict.keys():
        median_min_epsilon.append(epsilon_range[np.argmin(median_angle_dict[key])])
    return median_min_epsilon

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

def calc_angle_epsilon(df,epsilon_values,x_coords,y_coords,vertex,truth_dir,column1,column2,energy_bins):
    """_summary_

    Parameters
    ----------
    df : Dataframe
        _description_
    epsilon_values : array_like
        _description_
    x_coords : string
        Name of column that contains the x-coordinates
    y_coords : string
        Name of column that contains the y-coordinates
    vertex : string
        Name of column that contains the vertex
    truth_dir : string
        Name of column that contains the truth direction
    column1 : string
        Output column name for epsilon direction vector
    column2 : string
        Output column name for the angle between the epsilon direction vector and the truth direction vector restricted 
        between 0 and 90 degrees
    energy_bins : array_like
        List of strings for querying each energy

    Returns
    -------
    df : Dataframe
        _description_
    """    
    df_ang_res_list = []
    for i,energy in tqdm(enumerate(energy_bins)):
        tmp = df.query(energy)
        notna = tmp[x_coords].notna()
        tmp[column1] = tmp[notna].progress_apply(lambda x: epsilon_radius_method(epsilon_values[i],x[x_coords],x[y_coords],x[vertex]),axis=1)
        tmp[column2] = tmp[notna].progress_apply(lambda x: calc_angle(x[column1],x[truth_dir]),axis=1)
        df_ang_res_list.append(tmp)
    df = pd.concat(df_ang_res_list)
    return df

def tan_ridge(x,y):
    y1 = np.append(y[::10],0)
    x1 = np.append(x[::10],0)

    y2 = np.insert(y[::10],0, 0)
    x2 = np.insert(x[::10],0, 0)
    
    diffx = (x2-x1)[1:len(x2-x1)-1]
    diffy = -(y2-y1)[1:len(y2-y1)-1]
    
    angle = -np.arctan2(diffx,diffy)
    dir = create_vector_angle(angle[0])
    return dir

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

def save_df(df,filepath,name):
    """
    Save dataframe in segments

    Parameters
    ----------
    df : Dataframe
        Dataframe to save
    filepath : String
        Pathname to directory where dataframe will be saved
    name : String
        Name to save dataframe as
    """
    df_r = np.concatenate([np.arange(0,len(df),10000),np.array([len(df)])])
    for i in tqdm(range(len(df_r)-1)):
        df[df_r[i]:df_r[i+1]].to_feather(os.path.join(filepath,f'{name}{i}.feather'))
    
def main():
    df = read_in_df('/media/volume/evaluation_data/evaluation/monodirectional_processed*')

    # make filelist of all results and sort based on stack number
    filelist = []
    for name in glob('/media/volume/evaluation_data/ridgefinder/datasets/eval_ims_10iter_log_results/*'):
        filelist.append(name)
    filelist.sort(key=lambda f: int(''.join(filter(str.isdigit, f))))

    # split dataframe indices into the the same stacks as when images were saved
    df_index = np.array_split(df.index.to_numpy(), 500)

    # read in and compile results files
    df_list = []
    for i, (file,idxs) in tqdm(enumerate(zip(filelist,df_index))):
        # read in csv as a dataframe and group all ridges together
        tmp = pd.read_csv(file).groupby('Contour ID',as_index=False).agg(list)
        # reduce frame list to unique elements
        tmp['Frame'] = tmp['Frame'].apply(lambda x: list(set(x))[0])
        tmp = tmp.sort_values('Frame')
        # line up frame index with dataframe indices
        tmp['Frame'] = tmp['Frame'].apply(lambda x: (x-1)+idxs[0])
        tmp['X'] = tmp['X'].apply(lambda x: np.array(x))
        tmp['Y'] = tmp['Y'].apply(lambda x: np.array(x))
        # group ridges by frame index
        tmp = tmp.groupby('Frame').agg(list)
        # find dataframe indices not in the tmp dataframe and insert a row of nans
        missing_idxs = np.array(list(set(idxs) - set(tmp.index.to_numpy())))
        if missing_idxs.size > 0:
            for j in missing_idxs:
                tmp.loc[j] = {'Contour ID':np.nan, ' ':np.nan, 'Pos.':np.nan, 'X':np.nan, 'Y':np.nan,
                                    'Length':np.nan, 'Class':np.nan}
        # set index to be the dataframe index
        tmp = tmp.sort_index().reset_index().set_index(pd.Index(idxs), drop=False)
        tmp.dropna(axis=0,how='any',inplace=True)
        tmp['Length'] = tmp['Length'].apply(lambda x: np.array([list(set(line))[0] for line in x]))
        df_list.append(tmp)
    ridge_df = pd.concat(df_list) # concatentate into a single dataframe
    df_ridge_subset = df[df.index.isin(ridge_df.index.values)] # get subset of dataframe that has a ridge for every event

    # add columns necessary for evaluation to the dataframe of ridgefinder results
    ridge_df.insert(len(ridge_df.columns),'xcam',df_ridge_subset['xcam'])
    ridge_df.insert(len(ridge_df.columns),'ycam',df_ridge_subset['ycam'])
    ridge_df.insert(len(ridge_df.columns),'qcam',df_ridge_subset['qcam'])
    ridge_df.insert(len(ridge_df.columns),'truth_dir_2d',df_ridge_subset['truth_dir_2d'])
    ridge_df.insert(len(ridge_df.columns),'truthE',df_ridge_subset['truthE'])
    ridge_df.insert(len(ridge_df.columns),'truth_vertex',df_ridge_subset['truth_vertex'])
    ridge_df.insert(len(ridge_df.columns),'track_length',df_ridge_subset['track_length'])
    ridge_df.insert(len(ridge_df.columns),'truth_vec',df_ridge_subset['truth_vec'])
    ridge_df.insert(len(ridge_df.columns),'truth_angle',df_ridge_subset['truth_angle'])

    ridge_df['coord_df'] = ridge_df.progress_apply(lambda x: remove_ridge_and_find_zero_dist(x.X,x.Y,x.Length),axis=1)
    ridge_df['coord_df'] = ridge_df['coord_df'].progress_apply(lambda x: concat_arrays(remove_ridges(find_zero_dists(x))))
    ridge_df['sorted_idx'] = ridge_df.progress_apply(lambda x: check_extent(x.coord_df),axis=1)

    # using array of sorted indices concatenate into one ridge
    ridge_df['x'] = ridge_df.progress_apply(lambda x: np.concatenate(x.coord_df.loc[x.sorted_idx,'x'].values),axis=1)
    ridge_df['y'] = ridge_df.progress_apply(lambda x: np.concatenate(x.coord_df.loc[x.sorted_idx,'y'].values),axis=1)

    # fit ridge with a spline
    ridge_df['spline_coords'] = ridge_df.progress_apply(lambda x: getspline(x.x,x.y,500),axis=1)

    # determine head-tail using the bragg curve
    ridge_df['dist_along_ridge'] = ridge_df['spline_coords'].progress_apply(lambda x: dist_along_curve(x,len(x[0])))
    ridge_df['max_ridge_len'] = ridge_df['dist_along_ridge'].progress_apply(lambda x: x.max())
    ridge_df['bragg_intensity'] = ridge_df.progress_apply(lambda x: get_intensity([x.spline_coords[0][::10],x.spline_coords[1][::10]],
                                                                                create_image(x.xcam,x.ycam,x.qcam,1,x_width,y_height)),axis=1)
    ridge_df['bragg_areas'] = ridge_df.progress_apply(lambda x: np.array(get_bragg_area(x.dist_along_ridge,x.bragg_intensity)),axis=1)

    # the predicted vertex is the first point along the subsampled ridge spline for the half that is determined to be the tail
    ridge_df['init_dir'] = ridge_df.progress_apply(lambda x: initdir_avg(x.spline_coords[0][::10],x.spline_coords[1][::10],
                                                                        x.bragg_intensity,x.dist_along_ridge[::10],2),axis=1)
    ridge_df['dist_from_truth'] = ridge_df.progress_apply(lambda x: np.linalg.norm(x.init_dir[1] - x.truth_vertex),axis=1)
    ridge_df['angle'] = ridge_df.progress_apply(lambda x: calc_angle(create_vector_angle(x.init_dir[0]),x.truth_dir_2d),axis=1)

    ridge_df = ridge_df.drop('coord_df',axis=1)
    ridge_df['spline_x'] = ridge_df['spline_coords'].progress_apply(lambda x: x[0])
    ridge_df['spline_y'] = ridge_df['spline_coords'].progress_apply(lambda x: x[1])
    ridge_df = ridge_df.drop('spline_coords',axis=1)
    ridge_df['ridge_vertex'] = ridge_df['init_dir'].progress_apply(lambda x: np.array(x[1]))
    ridge_df['init_dir'] = ridge_df['init_dir'].progress_apply(lambda x: x[0])

    ridge_df['ridge_ratio'] = ridge_df.progress_apply(lambda x: x.dist_along_ridge.max()/x.track_length,axis=1)
    ridge_df['x_reversed'] = ridge_df.progress_apply(lambda x: reverse_coords(x.x,x.y,x.ridge_vertex)[0],axis=1)
    ridge_df['y_reversed'] = ridge_df.progress_apply(lambda x: reverse_coords(x.x,x.y,x.ridge_vertex)[1],axis=1)

    # ridge_df['spline'] = ridge_df.progress_apply(lambda x: np.vstack([x['spline_x'],x['spline_y']]).T,axis=1)

    # find closest spline point to truth vertex
    ridge_df['vertex_idx'] = ridge_df.progress_apply(lambda x: np.linalg.norm(x.truth_vertex - x.spline,axis=1).argmin(),axis=1)
    ridge_df['cheat_vertex'] = ridge_df.progress_apply(lambda x: x.spline[x.vertex_idx],axis=1)
    ridge_df['cheat_dist'] = ridge_df.progress_apply(lambda x: np.linalg.norm(x.truth_vertex-x.cheat_vertex),axis=1)

    ridge_df['mid_ridge_point'] = ridge_df.progress_apply(lambda x: np.array([x.x_reversed[:int(len(x.x_reversed)/2)][-1],
                                                                              x.y_reversed[:int(len(x.y_reversed)/2)][-1]]),axis=1)
    ridge_df['mid_ridge_dir'] = ridge_df.progress_apply(lambda x: create_vector(x.ridge_vertex,x.mid_ridge_point),axis=1)

    # using the region around the predicted vertex determine direction
    epsilon_range = np.linspace(0,6/conversion_factor,100)
    energy_bins = ['truthE <= 6']
    energy_splits = np.arange(int(df['truthE'].min())+1,int(df['truthE'].max()))
    for i in range(len(energy_splits)-1):
        energy_bins.append(f'{energy_splits[i]} < truthE <= {energy_splits[i+1]}')
    energy_bins.append('14 < truthE')
    ridge_ang_res_cheat = check_epsilon(ridge_df,'spline_x','spline_y','cheat_vertex',energy_bins,epsilon_range)
    ridge_ang_res = check_epsilon(ridge_df,'spline_x','spline_y','ridge_vertex',energy_bins,epsilon_range)
    ridge_median_min_epsilon_cheat=find_optimal_epsilon(ridge_ang_res_cheat,epsilon_range)
    ridge_median_min_epsilon=find_optimal_epsilon(ridge_ang_res,epsilon_range)

    ridge_df = calc_angle_epsilon(ridge_df,ridge_median_min_epsilon_cheat,
                                  'spline_x','spline_y','cheat_vertex','epsilon_dir','epsilon_angle',energy_bins)
    ridge_df = calc_angle_epsilon(ridge_df,ridge_median_min_epsilon,
                                  'spline_x','spline_y','ridge_vertex','epsilon_dir_ridge','epsilon_angle_ridge',energy_bins)

    save_df(ridge_df.drop('spline',axis=1),'/media/volume/evaluation_data/ridgefinder/datasets/','ridgefinder_df_processed')

if __name__ == '__main__':
    main()