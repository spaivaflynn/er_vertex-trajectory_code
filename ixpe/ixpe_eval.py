import pandas as pd
import numpy as np
from tqdm import tqdm #progressbar
tqdm.pandas()
import matplotlib.pyplot as plt
import matplotlib.patches as pat
from matplotlib_scalebar.scalebar import ScaleBar
from mpl_toolkits.axes_grid1 import make_axes_locatable
import os
import scipy as sp
from glob import glob
import warnings
import bisect
warnings.simplefilter('ignore', np.RankWarning)

x_axis = [1,0] # x-axis as array
y_axis = [0,1] # y-axis as array
x_width = 2048 # x-dimension of camera in pixels
y_height = 1152 # y-dimension of camera in pixels
bin_fact = 4 # binning factor
thresh = 1e-15 # image threshold, intensity lower is set to 0 
smooth_fact = 1 # 
scale_factor = (x_width//bin_fact)/8 # scale factor when converting from DEGRAD's coordinates to the camera's
conversion_factor = 80/x_width # conversion factor between pixels and mm
shiftx = x_width//bin_fact//2 # distance to shift coordinates in x when converting from DEGRAD's coordinates to the camera's
shifty = y_height//bin_fact//2 # distance to shift coordinates in y when converting from DEGRAD's coordinates to the camera's
w0 = 5 # weighting factor for charge within the horseshoe region

def create_image(x,y,q,bin_factor, x_width, y_height):
    """
    Given charge coordinates, intensity, binning factor, and image dimensions create a log-scaled image

    Parameters
    ----------
    x : Array_like
        The x-coordinates of the charge distribution
    y : Array_like
        The y-coordinates of the charge distribution
    q : Array_like
        The intensity of each charge coordinate
    bin_factor : Int
        The number of pixels averaged over
    x_range : Int
        x-dimension of image
    y_range : Int
        y_dimension of image

    Returns
    -------
    im : Array_like
        Image in the form of a 2d-histogram
    """
    im = np.histogram2d(x=x,y=y,weights=q,
                   bins=(x_width//bin_factor,y_height//bin_factor),
                        range=((0,x_width),(0,y_height)))[0].T #transpose makes x and y as they should be
    return im

def process_ims(x,y,q,smooth_fact,threshold,bin_fact,x_width,y_height):
    """
    Gaussian smooth and bin images

    Parameters
    ----------
    x : Array_like
        The x-coordinates of the charge distribution
    y : Array_like
        The y-coordinates of the charge distribution
    q : Array_like
        The intensity of each charge coordinate
    smooth_fact : Float
        Smoothing factor, the sigma of the Gaussian kernel
    threshold : Float
        Image threshold, intensity lower is set to 0 
    bin_fact : Int
        The number of pixels averaged over
    x_width : Int
        x_dimension of image
    y_height : Int
        y_dimension of image

    Returns
    -------
    x : Array_like
        Smoothed and binned x-coordinates of the charge distribution
    y : Array_like
        Smoothed and binned y-coordinates of the charge distribution
    intensity : Array_like
        The intensity of each smoothed and binned coordinate
    """    
    im = create_image(x,y,q,bin_fact,x_width,y_height)
    smooth_im = sp.ndimage.gaussian_filter(im,smooth_fact)
    smooth_im[smooth_im< threshold] = 0
    y,x = np.where(smooth_im > 0)
    intensity = smooth_im[y,x]
    return x,y,intensity        

def create_vector(point1, point2):
    """
    Create a unit vector from point1 to point2

    Parameters
    ----------
    point1 : Array-like
        The x,y coordinates of the first point
    point2 : Array-like
        The x,y coordinates of the second point

    Returns
    -------
    vec : Array_like
        Unit vector
    """  
    v = (point2[0] - point1[0], point2[1] - point1[1])
    mag = np.sqrt((point2[0] - point1[0])**2 + (point2[1] - point1[1])**2)
    vec = np.abs(v/mag)
    return vec

def calc_angle(vec1, vec2):
    """
    Calculate angle between 2 vectors

    Parameters
    ----------
    vec1 : Array_like
        First vector
    vec2 : _type_
        Second vector

    Returns
    -------
    cos_theta : Float
        cos(theta) 
    theta : Float
        Angle restricted between 0 and 90 degrees
    """
    dot_prod = np.dot(vec1,vec2)
    vec1_mag = np.linalg.norm(vec1)
    vec2_mag = np.linalg.norm(vec2)
    cos_theta = dot_prod/(vec1_mag*vec2_mag)
    theta = np.arccos(cos_theta)
    return cos_theta, theta

def rotate_line(x, y, theta):
    """
    Rotates a line by an angle thetga

    Parameters
    ----------
    x : Array_like
        x-coordinates of line
    y : Array_like
        y-coordinates of line
    theta : Float
        Angle of rotation in radians

    Returns
    -------
    line : Array_like
        xy-coordinates of the rotated line
    """    
    x_r = np.cos(theta) * x - np.sin(theta) * y
    y_r = np.sin(theta) * x + np.cos(theta) * y
    line = [x_r, y_r]
    return line

def find_barycenter(x,y,q):
    """
    Finds the charge weighted mean of the distribution

    Parameters
    ----------
    x : Array_like
        x-coordinates of the charge distribution
    y : Array_like
        y-coordinates of the charge distribution
    q : Array_like
        The intensity of each charge coordinate

    Returns
    -------
    [x_o, y_o] : Array_like
        Barycenter, charge weighted mean
    """   
    sum_charge = sum(q)
    x_o = sum(x * q)/sum_charge
    y_o = sum(y * q)/sum_charge
    return [x_o, y_o]

def calc_phi(x, y, q):
    """
    Calculates the angle at which the charge distribution is either maximum or minimum

    Parameters
    ----------
    x : Array_like
        x-coordinates of the charge distribution
    y : Array_like
        y-coordinates of the charge distribution
    q : Array_like
        The intensity of each charge coordinate

    Returns
    -------
    phi : Float
        Angle at which the charge distribution is either maximum or minimum
    phi_prime : Float
        Angle 90 degrees from phi
    """    
    numerator = 2 * sum(q * x * y)
    denominator = sum(q * (y**2 - x**2))
    phi = -1/2 * np.arctan2(numerator,denominator)
    if phi < 0:
        phi = phi + np.pi
    if phi > np.pi/2:
        phi_prime = phi - np.pi/2
    else:
        phi_prime = phi + np.pi/2
    return phi, phi_prime

def max_min_phi(x,y,q,phi, phi_prime):
    """
    Determine whether phi and phi_prime maximizes or minimizes the second moment

    Parameters
    ----------
    x : Array_like
        x-coordinates of the charge distribution
    y : Array_like
        y-coordinates of the charge distribution
    q : Array_like
        The intensity of each charge coordinate
    phi : Float
        Angle at which the charge distribution is either maximum or minimum
    phi_prime : Float
        Angle 90 degrees from phi

    Returns
    -------
    phi_max
        Angle that maximizes the second moment
    phi_min
        Angle that minimizes the second moment
    """    
    if second_moment(x,y,q,phi) > second_moment(x,y,q,phi_prime):
        phi_max = phi
        phi_min = phi_prime
    else:
        phi_max = phi_prime
        phi_min = phi
    return phi_max, phi_min

def second_moment(x, y, q, phi):
    """
    Finds the charge weighted variance of the charge distribution

    Parameters
    ----------
    x : Array_like
        x-coordinates of the charge distribution
    y : Array_like
        y-coordinates of the charge distribution
    q : Array_like
        The intensity of each charge coordinate
    phi : Float
        Angle from the positive x-axis

    Returns
    -------
    m2 : Float
        Second moment, charge weighted variance 
    """    
    m2 = sum(q * (x * np.cos(phi) + y * np.sin(phi))**2)/sum(q)
    return m2

def third_moment(x, y, q, phi):
    """
    Finds the charge weighted skewness of the charge distribution

    Parameters
    ----------
    x : Array_like
        x-coordinates of the charge distribution
    y : Array_like
        y-coordinates of the charge distribution
    q : Array_like
        The intensity of each charge coordinate
    phi : Float
        Angle from the positive x-axis

    Returns
    -------
    m3 : Float
        Third moment, charge weighted skewness
    """    
    m3 = sum(q * (x * np.cos(phi) + y * np.sin(phi))**3)/sum(q)
    return m3

def check_m3(x,y,major_vec,m3):
    """
    Determines whether charge coordinates are in the head or tail of the track

    Parameters
    ----------
    x : Array_like
        x-coordinates of the charge distribution
    y : Array_like
        y-coordinates of the charge distribution
    major_vec : Array_like
        x-axis rotated by phi_max 
    m3 : Float
        Third moment, charge weighted skewness

    Returns
    -------
    kept : Array_like
        Boolean array of coordinates in the tail 
    """    
    vecs = np.vstack([x,y]).T
    prods = np.dot(vecs,major_vec)
    if m3 > 0:
        kept = prods > 0
    else:
        kept = prods < 0
    return kept

def choose_radii(radii_df,energy_splits,cuts,energy_bins,energy,epsilon):
    """
    Using the radii dataframe, select the inner and outer radii for each energy and epsilon range

    Parameters
    ----------
    radii_df : Dataframe
        Dataframe of innner and outer radii for each energy and eccentricity range
    energy_splits : Array_like
        Integer array of energy values
    cuts : Array_like
        List of strings for querying each eccentricity range
    energy_bins : Array_like
        List of strings for querying each energy
    energy : Float
        Energy of event
    epsilon : Float
        Value proportional to the eccentricity of the track

    Returns
    -------
    radii : Array_like
        Array of inner and outer radii for event
    """    
    epsilon_splits = np.array([3,5,8])
    if 8 <= epsilon:
        if energy < energy_splits[0]:
            radii = np.array(radii_df[cuts[3]][energy_bins[0]])
        elif energy > energy_splits[-1]:
            radii = np.array(radii_df[cuts[3]][energy_bins[-1]])
        else:
            ene_bis = bisect.bisect(energy_splits,energy)
            radii = np.array(radii_df[cuts[3]][energy_bins[ene_bis]])
    elif 3 <= epsilon:
        eps_bis = bisect.bisect(epsilon_splits,epsilon)
        ene_bis = bisect.bisect(energy_splits,energy)
        radii = np.array(radii_df[cuts[eps_bis]][energy_bins[ene_bis]])
    else:
        ene_bis = bisect.bisect(energy_splits,energy)
        radii = np.array(radii_df[cuts[0]][energy_bins[ene_bis]])
    return radii

def fit_distribution(df,cut,bins,fit,function=False,forced=False,count=30):
    """
    Fit distribution to determine the distance along the major axis the vertex is predicted. The distribution is the major axis length 
    against the distance between the origin and the true vertex for the first and second moment analysis. For the first moment analysis 
    the origin is the barycenter, for the second momen analysis the origin is the first predicted vertex.

    Parameters
    ----------
    df : Dataframe
        Dataframe containing data
    cut : String
        String used to query the eccentricity range
    bins : Array_like
        Bin edges for binning major axis length
    fit : Callable
        Model function, it must take variables as an input
    function : bool, optional
        For the second moment analysis, by default False
    forced : bool, optional
        If correct head-tail has been forced, by default False
    count : int, optional
        Number of points required in a bin to include it when fitting, by default 30

    Returns
    -------
    x_dat : Array_like
        x-coordinates of distribution
    popt : Array_like
        Optimal values for function parameters to minimize the sum of squared residuals
    chisq : Float
        Reduced chi-squared
    m2_binned : Dataframe
        Dataframe of binned coordinates and coordinates for fit
    """    
    try: 
        m2 = 'm2_max_len' # column name of major axis length
        vertex_dist = 'vertex_dist' # column name of distance between true vertex and either option
        if function:
            m2 = m2+'_f'
            vertex_dist = vertex_dist+'_f'
        if forced:
            m2 = m2+'_forced'
            vertex_dist = vertex_dist+'_forced' # column names
        tmp = df.query(cut) # eccentricity range
        tmp['m2_binned'] = pd.cut(tmp[m2],bins) # bin major axis length by input bins
        # group the distance between the vertex and either barycenter or reconstructed vertex by the major axis length
        m2_tmp = tmp.groupby('m2_binned', observed=True)[vertex_dist].agg(mean='mean',median='median',
                                                                          sem='sem',count='count',std='std').reset_index()
        m2_binned = m2_tmp.query(f'count >= {count}').reset_index()
        # get bin midpoints and widths for binned major axis lenth
        m2_binned['bin_mid'] = m2_binned['m2_binned'].apply(lambda x: (x.right + x.left)/2)
        m2_binned['bin_width'] = m2_binned['m2_binned'].apply(lambda x: (x.right - x.left))
        x_dat = m2_binned['bin_mid'].astype(float)
        y_dat = m2_binned['median']
        y_err = m2_binned['sem']
        # fit a polynomial to the mean vertex distance in each bin and the midpoints
        popt,_ = sp.optimize.curve_fit(fit,x_dat,y_dat,sigma=y_err,absolute_sigma=True)
        y_fit = fit(x_dat,*popt)
        chisq = np.sum(((y_dat - y_fit)/(1.96*m2_binned['sem']))**2)/((len(bins)-1 - len(popt)) + 1)
    except:
        x_dat = []
        y_fit = []
        popt = 0
        chisq = 0
        m2_binned = []
    return x_dat,popt,chisq,m2_binned

def check_in_horshoe(center, x, y, r1, r2):
    """
    Determines whether charge coordinates are within a horseshoe region around the predicted vertex

    Parameters
    ----------
    center : Array_like
        Origin of charge distribution
    x : Array_like
        x-coordinates of the charge distribution in the tail
    y : Array_like
        y-coordinates of the charge distribution in the tail
    r1 : Float
        Inner radius of horseshoe
    r2 : Float
        Outer radius of horseshoe

    Returns
    -------
    bool_arr
        Boolean array of coordinates within the horseshoe region
    """    
    dist = np.linalg.norm(np.vstack([x,y]).T-center,axis=1)
    bool_arr =  np.logical_and(dist > r1, dist < r2)
    return bool_arr

def weighting_func(x,y, vertex, const):
    """
    Weight charge inversely to the distance from the predicted vertex

    Parameters
    ----------
    x : Array_like
        x-coordinates
    y : Array_like
        y-coordinates
    vertex : Array_like
        Predicted vertex
    const : Float
        Weighting factor, determined to optimize angular resolution

    Returns
    -------
    np.exp(-dist/const) : Array_like
        Weight for each coordinate
    """    
    dist = np.linalg.norm(vertex - np.vstack([x,y]).T,axis=1)
    return np.exp(-dist/const)

def line_fit(x,a,b):
    """
    Equation of a line

    Parameters
    ----------
    x : Array_like
        x-coordinates
    a : Float
        Coefficient
    b : Float
        y-intercept

    Returns
    -------
    a * x + b : Array_like
        y-coordinates of line
    """    
    return a * x + b

def head_tail(axis,m3):
    """
    Determine head-tail using the third moment

    Parameters
    ----------
    axis : Array_like
        First major Axis of the charge distribution
    m3 : Float
        Third moment, charge weighted skewness

    Returns
    -------
    axis : Array_like
        Vector that points from the tail to the head
    """    
    if m3 > 0:
        axis = np.array(axis)*-1
    else:
        axis = np.array(axis)
    return axis

def dist_along_axis(coeffs, fit, m2, epsilon):
    """
    Using the fit for each eccentricity and energy range, the second moment, and the eccentricity, determine the distance along the major axis
    to predict the vertex

    Parameters
    ----------
    coeffs : Dataframe
        Dataframe of coefficients for the fits for each eccentricity and energy range
    fit : Callable
        Model function, it must take variables as an input
    m2 : Float
        Second moment, charge weighted variance 
    epsilon : Float
        Value proportional to the eccentricity of the track

    Returns
    -------
    dist : Float
        Distance along the major axis the vertex is predicted to be
    """    
    # dist2 = fit(m2,*coeffs['3 <= epsilon'])
    if epsilon < 3:
        dist = fit(m2,*coeffs['3 <= epsilon'])
    elif 3 <= epsilon < 5:
        dist = fit(m2,*coeffs['3 <= epsilon < 5'])
    elif 5 <= epsilon < 8:
        dist = fit(m2,*coeffs['5 <= epsilon < 8'])
    elif 8 <= epsilon:
        dist = fit(m2,*coeffs['8 <= epsilon'])
    return dist

def read_in_df(filepath):
    """
    Read in a segmented dataframe

    Parameters
    ----------
    filepath : String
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
    df = read_in_df('/media/volume/model_data_2/datasets/monodirectional_processed*')
    radii_df = pd.read_feather('/media/volume/refdata-save-4/ixpe/radii_df.feather')
    df.rename(columns = {'col':'xcam', 'row':'ycam', 'intensity':'qcam', 'colmin':'xcam_min', 'colmax':'xcam_max', 'rowmin':'ycam_min',
                      'rowmax':'ycam_max'}, inplace=True)
    df = df.loc[df['x'].progress_apply(lambda x: len(x) > 0)]
    df = df.loc[df['qcam'].progress_apply(lambda x: len(x) > 0)]
    df['qsum'] = df['qcam'].progress_apply(sum)
    df['qcam'] = df['qcam'].progress_apply(lambda x: x/sum(x))
    df = df.loc[df['xcam_min'] != 0]
    df = df.loc[df['ycam_min'] != 0]
    df = df.loc[df['xcam_max'] != 2047]
    df = df.loc[df['ycam_max'] != 1151]
    df = df.loc[df['z'].progress_apply(lambda z: z.max() < 10)]
    df = df.loc[df['x'].progress_apply(lambda x: x.max() < 4 and x.min() > -4)]
    df = df.loc[df['y'].progress_apply(lambda y: y.max() < 2.25 and y.min() > -2.25)].reset_index()
    df['x_in_cam'] = df['x'].progress_apply(lambda x: (x * scale_factor + shiftx))
    df['y_in_cam'] = df['y'].progress_apply(lambda y: (y * scale_factor + shifty))
    df['truth_vertex'] = df.progress_apply(lambda x: np.array([x.x_in_cam[0],x.y_in_cam[0]]),axis=1)
    df['truth_dir_2d'] = df['truth_dir'].progress_apply(lambda x: x[:2])
    df['truth_dir_2d'] = df['truth_dir_2d'].progress_apply(lambda x: x/np.sqrt(x[0]**2 + x[1]**2))
    df['truth_vec'] = df.progress_apply(lambda x: create_vector([x.x[0],x.y[0]],[x.x[1],x.y[1]]), axis=1)
    df['truth_angle'] = df.progress_apply(lambda x: calc_angle(x.truth_dir_2d, x.truth_vec), axis=1)
    df['track_length'] = df.progress_apply(lambda x: np.linalg.norm([x.xcam_max - x.xcam_min, x.ycam_max - x.ycam_min]), axis=1)

    # gaussian smooth and 4x4 bin the images
    df[['x_smooth','y_smooth','q_smooth']] = df.progress_apply(lambda x: pd.Series(process_ims(x.xcam,x.ycam,x.qcam,smooth_fact,thresh,
                                                                                               bin_fact,x_width,y_height)),axis=1)
    df['bary_center'] = df.progress_apply(lambda x: find_barycenter(x.x_smooth, x.y_smooth, x.q_smooth), axis=1)

    # shift coordinates so barycenter is origin
    df['x_vals'] = df.progress_apply(lambda x: x.x_smooth - x.bary_center[0], axis=1)
    df['y_vals'] = df.progress_apply(lambda x: x.y_smooth - x.bary_center[1], axis=1)
    df['x_track'] = df.progress_apply(lambda x: x.x * scale_factor + shiftx - x.bary_center[0], axis=1)
    df['y_track'] = df.progress_apply(lambda x: x.y * scale_factor + shifty - x.bary_center[1], axis=1)
    df['vertex'] = df.progress_apply(lambda x: [x.x_track[0], x.y_track[0]], axis=1)
    df['vertex_dist'] = df.progress_apply(lambda x: np.linalg.norm(x.vertex - [0,0]), axis=1)
    df['phis'] = df.progress_apply(lambda x: calc_phi(x.x_vals, x.y_vals, x.q_smooth), axis=1)
    df['phi_max_min'] = df.progress_apply(lambda x: max_min_phi(x.x_vals, x.y_vals, x.q_smooth, x.phis[0], x.phis[1]), axis=1)

    # use value of phi so that m2 is max
    df['m2_max'] = df.progress_apply(lambda x: second_moment(x.x_vals, x.y_vals, x.q_smooth, x.phi_max_min[0]), axis=1)
    df['m2_min'] = df.progress_apply(lambda x: second_moment(x.x_vals, x.y_vals, x.q_smooth, x.phi_max_min[1]), axis=1)
    df['m2_min_len'] = df.progress_apply(lambda x: np.sqrt(x.m2_min), axis=1)
    df['m2_max_len'] = df.progress_apply(lambda x: np.sqrt(x.m2_max), axis=1)
    df['epsilon'] = df.progress_apply(lambda x: x.m2_max/x.m2_min, axis=1)

    # axes defined by angle rotated counterclockwise from positive x-axis 
    df['major_axis'] = df.progress_apply(lambda x: rotate_line(x_axis[0], x_axis[1], theta=(x.phi_max_min[0])), axis=1)
    df['minor_axis'] = df.progress_apply(lambda x: rotate_line(x_axis[0], x_axis[1], theta=(x.phi_max_min[1])), axis=1)
    df['m3'] = df.progress_apply(lambda x: third_moment(x.x_vals, x.y_vals, x.qcam, x.phi_max_min[0]), axis=1)
    df['major_vec'] = df.progress_apply(lambda x: head_tail(x.major_axis,x.m3),axis=1)
    df['major_truth_angle'] = df.progress_apply(lambda x: calc_angle(x.major_axis, x.truth_dir_2d), axis=1)

    # for each energy and epsilon range fit the distribution of the distance between the vertex and barycenter and the length of the major axis
    energy_bins = ['truthE <= 6']
    energy_splits = np.arange(int(df['truthE'].min())+1,int(df['truthE'].max()))
    for i in range(len(energy_splits)-1):
        energy_bins.append(f'{energy_splits[i]} < truthE <= {energy_splits[i+1]}')
    energy_bins.append('14 < truthE') # array of queries for each energy
    cuts = ['3 <= epsilon', '3 <= epsilon < 5', '5 <= epsilon < 8','8 <= epsilon'] # eccentricity ranges

    coeffs = {}
    chisq_dict = {}
    df_bin_dict = {}
    for i,cut in enumerate(cuts):
        tmp_df = df.query(cut)
        coeffs[cut] = []
        chisq_dict[cut] = []
        df_bin_dict[cut] = []
        for energy in energy_bins[:1]:
            tmp = tmp_df.query(energy)
            bins = np.linspace(0,100,61) # larger bins for lowest energy
            _,p,chisq,m2_binned = fit_distribution(tmp,cut,bins,line_fit)
            coeffs[cut].append(p)
            chisq_dict[cut].append(chisq)
            df_bin_dict[cut].append(m2_binned)
        for energy in energy_bins[1:]:
            tmp = tmp_df.query(energy)
            bins = np.linspace(0,100,21)
            _,p,chisq,m2_binned = fit_distribution(tmp,cut,bins,line_fit)
            coeffs[cut].append(p)
            chisq_dict[cut].append(chisq)
            df_bin_dict[cut].append(m2_binned)  
    coeffs_df = pd.DataFrame.from_dict(coeffs)

    # for each energy use the calculated fit to find the distance along the major axis from the barycenter for the reconstructed vertex
    df_energy_list = []
    for i,energy in enumerate(energy_bins):
        tmp = df.query(energy)
        tmp['func_dist'] = tmp.apply(lambda x: dist_along_axis(coeffs_df.loc[i],line_fit,x.m2_max_len,x.epsilon),axis=1)
        df_energy_list.append(tmp)
    df = pd.concat(df_energy_list)

    df['recon_vertex_1st'] = df.progress_apply(lambda x: np.array([x.func_dist[0] * x.major_axis[0], 
                                                                   x.func_dist[0] * x.major_axis[1]]) if x.m3 > 0 
                                                                   else np.array([-x.func_dist[0] * x.major_axis[0],
                                                                                  -x.func_dist[0] * x.major_axis[1]]), axis=1)
    df['recon_vertex_1st_cam'] = df['recon_vertex_1st'] + df['bary_center'] # shift back to camera coords
    df['dist_from_truth_1st_cam'] = df.progress_apply(lambda x: np.linalg.norm(x.recon_vertex_1st_cam - x.truth_vertex),axis=1)
    df['dist_from_truth_1st'] = df.progress_apply(lambda x: np.linalg.norm(x.vertex - x.recon_vertex_1st),axis=1)

    df['line_bool_arr'] = df.progress_apply(lambda x: check_m3(x.x_vals,x.y_vals,x.major_axis,x.m3), axis=1)
    df['x_near_vertex'] = df.progress_apply(lambda x: x.x_vals[x.line_bool_arr], axis=1)
    df['y_near_vertex'] = df.progress_apply(lambda x: x.y_vals[x.line_bool_arr], axis=1)
    df['q_near_vertex'] = df.progress_apply(lambda x: x.q_smooth[x.line_bool_arr], axis=1)

    # choose radii of horseshoe region based on energy and eccentricity
    df['radii'] = df.progress_apply(lambda x: choose_radii(radii_df,energy_splits,cuts,energy_bins,x.truthE,x.epsilon), axis=1)
    df['horshoe_bool'] = df.progress_apply(lambda x: check_in_horshoe(center=[0,0],x=x.x_near_vertex,y=x.y_near_vertex,
                                                                        r1=x.radii[0], r2=x.radii[1]), axis=1)
    df['x_in_shoe_f'] = df.progress_apply(lambda x: x.x_near_vertex[x.horshoe_bool_f], axis=1)
    df['y_in_shoe_f'] = df.progress_apply(lambda x: x.y_near_vertex[x.horshoe_bool_f], axis=1)
    df['q_in_shoe_f'] = df.progress_apply(lambda x: x.q_near_vertex[x.horshoe_bool_f], axis=1)

    # make reconstructed vertex new origin
    df['func_center'] = df.progress_apply(lambda x: [x.func_vertex[0]+x.bary_center[0], x.func_vertex[1]+x.bary_center[1]], axis=1)

    # shift coordinates
    df['x_vals_f'] = df.progress_apply(lambda x: x.x_in_shoe_f + x.bary_center[0] - x.func_center[0], axis=1)
    df['y_vals_f'] = df.progress_apply(lambda x: x.y_in_shoe_f + x.bary_center[1] - x.func_center[1], axis=1)
    df['x_track_f'] = df.progress_apply(lambda x: x.x * scale_factor + shiftx - x.func_center[0], axis=1)
    df['y_track_f'] = df.progress_apply(lambda x: x.y * scale_factor + shifty - x.func_center[1], axis=1)
    df['vertex_f'] = df.progress_apply(lambda x: [x.x_track_f[0], x.y_track_f[0]], axis=1)

    # weight charge inversely to distance from reconstructed vertex
    df['weighted_charge'] = df.progress_apply(lambda x: x.q_in_shoe_f*weighting_func(x.x_in_shoe_f, x.y_in_shoe_f, x.vertex_f, w0), axis=1)
    charge_in_shoe = df['weighted_charge'].apply(len) > 0

    df['phis_f'] = df.progress_apply(lambda x: calc_phi(x.x_vals_f, x.y_vals_f, x.weighted_charge), axis=1)
    error_rows = []
    for i, row in df.iterrows():
        try:
            max_min_phi(row['x_vals_f'], row['y_vals_f'], row['weighted_charge'], row['phis_f'][0], row['phis_f'][1])
        except Exception as e: 
            error_rows.append(i)
    df = df.drop(error_rows, axis=0)
    df['phis_f_max_min'] = df.progress_apply(lambda x: max_min_phi(x.x_vals_f,
                                                                   x.y_vals_f, x.weighted_charge, x.phis_f[0], x.phis_f[1]), axis=1)
    
    # use value of phi_v that makes m2_v max
    df['m2_max_f'] = df.progress_apply(lambda x: second_moment(x.x_vals_f, x.y_vals_f, x.weighted_charge, x.phis_f_max_min[0]), axis=1)
    df['m2_min_f'] = df.progress_apply(lambda x: second_moment(x.x_vals_f, x.y_vals_f, x.weighted_charge, x.phis_f_max_min[1]), axis=1)
    df['m2_max_len_f'] = df['m2_max_f'].progress_apply(lambda x: np.sqrt(x))
    df['m2_min_len_f'] = df['m2_min_f'].progress_apply(lambda x: np.sqrt(x))

    # axes defined by angle rotated counterclockwise from positive x-axis  
    df['major_axis_f'] = df.progress_apply(lambda x: rotate_line(x_axis[0], x_axis[1], theta=(x.phis_f_max_min[0])) , axis=1)
    df['minor_axis_f'] = df.progress_apply(lambda x: rotate_line(x_axis[0], x_axis[1], theta=(x.phis_f_max_min[1])) , axis=1)
    df['m3_f'] = df.progress_apply(lambda x: third_moment(x.x_vals_f, x.y_vals_f, x.weighted_charge, x.phis_f_max_min[0]), axis=1)
    df['vertex_dist_f'] = df.progress_apply(lambda x: np.linalg.norm(x.vertex_f - [0,0]), axis=1)
        
    # for each energy and epsilon range fit the distribution of the distance between the vertex and the reconstructed vertex
    # and the length of the second major axis
    coeffs_f = {}
    chisq_f_dict = {}
    df_bin_f_dict = {}
    for i,cut in enumerate(cuts):
        tmp_df = df.query(cut)
        coeffs_f[cut] = []
        chisq_f_dict[cut] = []
        df_bin_f_dict[cut] = []
        for energy in energy_bins[:1]:
            tmp = tmp_df.query(energy)
            bins = np.linspace(0,100,61) # larger bins for lowest energy
            _,p,chisq,m2_binned = fit_distribution(tmp,cut,bins,line_fit,function=True)
            coeffs_f[cut].append(p)
            chisq_f_dict[cut].append(chisq)
            df_bin_f_dict[cut].append(m2_binned)
        for energy in energy_bins[1:]:
            tmp = tmp_df.query(energy)
            bins = np.linspace(0,100,21)
            _,p,chisq,m2_binned = fit_distribution(tmp,cut,bins,line_fit,function=True)
            coeffs_f[cut].append(p)
            chisq_f_dict[cut].append(chisq)
            df_bin_f_dict[cut].append(m2_binned)  
    coeffs_f_df = pd.DataFrame.from_dict(coeffs_f)
    
    df_energy_list = []
    for i,energy in enumerate(energy_bins):
        tmp = df.query(energy)
        tmp['func_dist_f'] = tmp.apply(lambda x: dist_along_axis(coeffs_f_df.loc[i],line_fit,x.m2_max_len_f,x.epsilon),axis=1)
        df_energy_list.append(tmp)
    df = pd.concat(df_energy_list)

    df['recon_vertex_2nd'] = df[charge_in_shoe].progress_apply(lambda x: np.array([x.func_dist_f[0] * x.major_axis_f[0],
                                                                                x.func_dist_f[0] * x.major_axis_f[1]]) if x.m3_f > 0 
                                                                                else np.array([-x.func_dist_f[0] * x.major_axis_f[0],
                                                                                                -x.func_dist_f[0] * x.major_axis_f[1]]), axis=1)
    df['recon_vertex_2nd_cam'] = df['recon_vertex_2nd'] + df['recon_vertex_1st_cam']
    df['dist_from_truth_2nd_cam'] = df.progress_apply(lambda x: np.linalg.norm(x.truth_vertex - x.recon_vertex_2nd_cam),axis=1)
    df['dist_from_truth_2nd'] = df[charge_in_shoe].progress_apply(lambda x: np.linalg.norm(x.vertex_f - x.recon_vertex_2nd),axis=1)
    df['major_truth_angle_f'] = df[charge_in_shoe].progress_apply(lambda x: calc_angle(x.major_axis_f, x.truth_dir_2d), axis=1)
    df['major_vec_f'] = df[charge_in_shoe].apply(lambda x: head_tail(x.major_axis_f,x.m3_f),axis=1)

    save_df(df,'/media/volume/model_data_2/datasets','ixpe_processed')

if __name__ == '__main__':
    main()