import pandas as pd
import numpy as np
from glob import glob
from ultralytics import YOLO
from tqdm import tqdm #progressbar
tqdm.pandas()

x_width = 2048 # x-dimension of camera in pixels
y_height = 1152 # y-dimension of camera in pixels
bin_fact = 1 # binning factor
scale_factor = (x_width//bin_fact)/8 # scale factor when converting from DEGRAD's coordinates to the camera's
conversion_factor = 80/x_width # conversion factor between pixels and mm
shiftx = x_width//bin_fact//2 # distance to shift coordinates in x when converting from DEGRAD's coordinates to the camera's
shifty = y_height//bin_fact//2 # distance to shift coordinates in y when converting from DEGRAD's coordinates to the camera's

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
    theta = np.arccos(cos_theta)
    return cos_theta, theta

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

def sorting_func(s):
    """
    Sort a string by digits within

    Parameters
    ----------
    s : string
        String to be sorted 

    Returns
    -------
    int(num) : int
        Int from string
    """    
    num = ''
    for ch in s:
        if ch.isdigit():
            num += ch
    return int(num)

def main():
    df = read_in_df('/media/volume/evaluation_data/evaluation/monodirectional_processed*')

    filelist = []
    for name in glob('/media/volume/model_data_2/yolo/2-15kev_isotropic/datasets/monodirectional_evaluate/*.png'):
        filelist.append(name)
    filelist.sort(key=sorting_func)
    # make a sorted file list of all images to evaluate
    # assumes each image name is the row index of the dataframe
    # file list order must be the same as the dataframe order otherwise evaluation doesn't work

    model = YOLO('/media/volume/model_data_2/yolo/2-15kev_isotropic/outputs/train5/weights/best.pt')

    file_arrays = np.array_split(filelist, 300)
    fileids = np.array_split(df.index.to_numpy(), 300)
    # split dataframe index and file list into chunks of 300 to evaluate at a time
    # due to RAM constraints other systems have different requirements

    df_list = []
    for array,idxs in tqdm(zip(file_arrays,fileids)):
        results = model.predict(list(array), batch = len(array), verbose = False, workers = 1, imgsz=512, rect=True)
        temp_df = pd.DataFrame() #YOLO results dataframe
        xmin = []
        xmax = []
        ymin = []
        ymax = []
        pred = [] #class prediction, should be 0 (ER) for each event in this sample
        prob = [] #class prediction confidence score between 0 and 1. 1 is most confident, 0 means the model has no idea
        frameIndex = []
        coords = {}
        #Fill coords dictionary with lists of each keypoint
        for i in range(0,2):
            coords[i] = []
        for i, (res,idx) in enumerate(zip(results,idxs)):
            boxes = res.boxes.xyxyn.cpu().numpy() #tensor of all of the boxes converted to 4 x Nboxes numpy array
            points = res.keypoints.xyn.cpu().numpy() #tensor of all sets of key points as (1 x 2) x NkeyPointSets array 
            data = res.boxes.data.cpu().numpy() #to get class prediction and class confidence score
            for datum, box, point in zip(data,boxes,points): #loop through all boxes and sets of key points in frame i
                frameIndex.append(int(idx)) #frame index
                xmin.append(box[0]*x_width - 1)
                ymin.append(box[1]*y_height - 1)
                xmax.append(box[2]*x_width + 1)
                ymax.append(box[3]*y_height + 1)
                pred.append(datum[5])
                prob.append(datum[4])
                #grab each of the N key points to put into the coords[j] list these are still normalized
                for j,p in enumerate(point):
                    coords[j].append(p)
        temp_df['frame'] = frameIndex #frame number
        temp_df['xmin'] = xmin
        temp_df['xmax'] = xmax
        temp_df['ymin'] = ymin
        temp_df['ymax'] = ymax
        temp_df['pred'] = pred
        temp_df['prob'] = prob
        for i in range(0,2):
            temp_df['p%s'%(i)] = coords[i]
        df_list.append(temp_df)

    yolo = pd.concat(df_list).reset_index()
    yolo.insert(int(len(yolo.columns)-2),'yolo_vertex',yolo.apply(lambda x: np.array([x.p0[0]*x_width,x.p0[1]*y_height]),axis=1))

    '''Now lets change the pj"s to pjx and pjy and also convert to resolution of the camera'''
    # Iterate over each of the keypoint columns in the DataFrame
    for col in yolo.columns[int(-2):]:
        # Extract x and y components from each column
        yolo[[f'{col}x', f'{col}y']] = pd.DataFrame(yolo[col].tolist(), index=yolo.index)
        # Drop the original column
        yolo.drop(columns=[col], inplace=True)

    '''Scale pjx and pjy to aspect ratio of images'''
    for i in range(0,2):
        yolo['p%sx'%(i)] *= x_width
        yolo['p%sy'%(i)] *= y_height

    grp = yolo.groupby('frame').agg(list) # group yolo df by frame number
    yolo = grp[grp['index'].apply(lambda x: len(x) == 1)].sort_values('frame') # only keep rows where there is one prediction per frame
    yolo = yolo.map(lambda x: x[0] if type(x) == list else x).reset_index()
    yolo.drop('index', axis=1, inplace=True)
    yolo.set_index('frame',inplace=True)
    
    tmp = df[df.index.isin(yolo.index.values)]
    yolo.insert(len(yolo.columns), 'truth_dir_2d', tmp['truth_dir_2d'])
    yolo.insert(len(yolo.columns), 'truthE', tmp['truthE'])
    yolo.insert(len(yolo.columns), 'truth_vertex', tmp['truth_vertex'])

    x_yolo = []
    y_yolo = []
    for idx,row in yolo.iterrows():
        x = []
        y = []
        for i in range(2):
            x.append(yolo.loc[idx,f'p{i}x'])
            y.append(yolo.loc[idx,f'p{i}y'])
        x_yolo.append(np.array(x))
        y_yolo.append(np.array(y))
    yolo['x_coords'] = x_yolo
    yolo['y_coords'] = y_yolo

    yolo['vec'] = yolo.apply(lambda x: create_vector([x.x_coords[0], x.y_coords[0]], [x.x_coords[1], x.y_coords[1]]), axis=1)
    yolo['angle'] = yolo.apply(lambda x: np.array(calc_angle(x.vec, x.truth_dir_2d)).flatten(), axis=1)
    yolo['dist_from_truth'] = yolo.apply(lambda x: np.linalg.norm(x.yolo_vertex - x.truth_vertex),axis=1)
    yolo.to_feather('/media/volume/model_data_2/yolo/2-15kev_isotropic/datasets/yolo_df.feather')

if __name__ == '__main__':
    main()