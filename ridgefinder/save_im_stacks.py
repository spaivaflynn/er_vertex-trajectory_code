import pandas as pd
import numpy as np
import scipy as sp
from glob import glob
from skimage.restoration import richardson_lucy
import tifffile as tiff
from tqdm import tqdm
tqdm.pandas()

def create_image(x,y,q,bin_factor, x_width, y_height):

    im = np.histogram2d(x=x,y=y,weights=q,
                   bins=(x_width//bin_factor,y_height//bin_factor),
                        range=((0,x_width),(0,y_height)))[0].T #transpose makes x and y as they should be
    return np.log10(im+1)

def gkern(gx,gy,x0,y0,sigx,sigy):
   
    axx = np.linspace(x0-(gx - 1) / 2., x0+(gx - 1) / 2., gx)
    axy = np.linspace(y0-(gy - 1) / 2., y0+(gy - 1) / 2., gy)
    gaussx = np.exp(-0.5 * np.square(axx - x0) / np.square(sigx))
    gaussy = np.exp(-0.5 * np.square(axy - y0) / np.square(sigy))
    kernel = np.outer(gaussy, gaussx)
    return kernel/np.sum(kernel)

def fourier_filter(im, sigx = 50,sigy = 50):   
    ft = sp.fft.fft2(im)
    ft = sp.fft.fftshift(ft)
    gk = gkern(im.shape[1],im.shape[0],im.shape[1]/2,im.shape[0]/2,sigx,sigy)
    int_im = sp.fftpack.ifftshift(ft*gk)
    new_im = np.abs(sp.fftpack.ifft2(int_im).real)
    return new_im

def deconvolution(im, num_iter=2, sigx=10, sigy=10):
  
    psf = gkern(im.shape[1],im.shape[0],0,0,sigx,sigy)
    im_list = [im]
    for i in range(num_iter):
        temp_im = richardson_lucy(im_list[i], psf, num_iter=5, clip=False)
        im_list.append(temp_im)
    return im_list

def to_uint8_sparse(stk, pct=(0,100), ignore_zeros=True, clip_negative=True, log=True):
    """
    Convert an image from RGB to 8-bit greyscale

    Parameters
    ----------
    stk : array_like
        Stack of images to be converted
    pct : tuple, optional
        _description_, by default (0,100)
    ignore_zeros : bool, optional
        _description_, by default True
    clip_negative : bool, optional
        Ensure all values are positive, by default True
    log : bool, optional
        To log-scale image, by default True

    Returns
    -------
    out : array_like
        Stack of images converted to 8-bit greyscale
    """    

    if log:
       stk[stk < 0] = 0
       stk = np.log10(stk+1)

    a = stk.astype(np.float32, copy=False)

    if clip_negative:
        a = np.maximum(a, 0)

    # Choose pixels to estimate contrast from
    sample = a[a != 0] if ignore_zeros else a.ravel()

    if sample.size == 0:                   # stack is all zeros
        return np.zeros_like(a, dtype=np.uint8)

    lo, hi = np.percentile(sample, pct)

    # Fallback if lo == hi (e.g. only one non-zero value)
    if hi <= lo:
        hi = lo + 1e-6

    out = np.clip(a, lo, hi)
    out = ((out - lo) / (hi - lo) * 255).astype(np.uint8)
    return out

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

x_width = 2048 # x-dimension of camera in pixels
y_height = 1152 # y-dimension of camera in pixels
bin_fact = 1 # binning factor
scale_factor = (x_width//bin_fact)/8 # scale factor when converting from DEGRAD's coordinates to the camera's
conversion_factor = 80/x_width # conversion factor between pixels and mm
shiftx = x_width//bin_fact//2 # distance to shift coordinates in x when converting from DEGRAD's coordinates to the camera's
shifty = y_height//bin_fact//2 # distance to shift coordinates in y when converting from DEGRAD's coordinates to the camera's

def main():
    df = read_in_df('/media/volume/model_data_2/datasets/monodirectional_processed*')

    # df.rename(columns = {'col':'xcam', 'row':'ycam', 'intensity':'qcam', 'colmin':'xcam_min', 'colmax':'xcam_max', 'rowmin':'ycam_min',
    #                 'rowmax':'ycam_max'}, inplace=True)
    df = df.loc[df['x'].apply(lambda x: len(x) > 0)]
    df = df.loc[df['qcam'].apply(lambda x: len(x) > 0)]
    df['xcam_min'] = df['xcam_min'].apply(lambda x: x/bin_fact)
    df['ycam_min'] = df['ycam_min'].apply(lambda y: y/bin_fact)
    df['xcam_max'] = df['xcam_max'].apply(lambda x: x/bin_fact)
    df['ycam_max'] = df['ycam_max'].apply(lambda y: y/bin_fact)
    df = df.loc[df['xcam_min'] != 0]
    df = df.loc[df['ycam_min'] != 0]
    df = df.loc[df['xcam_max'] != x_width/bin_fact-1]
    df = df.loc[df['ycam_max'] != y_height/bin_fact-1]
    df = df.loc[df['x'].apply(lambda x: x.max() < 4 and x.min() > -4)]
    df = df.loc[df['y'].apply(lambda y: y.max() < 2.25 and y.min() > -2.25)].reset_index()
    df['x_in_cam'] = df['x'].apply(lambda x: x * scale_factor + shiftx)
    df['y_in_cam'] = df['y'].apply(lambda x: x * scale_factor + shifty)

    df = df.query('6 <= truthE')

    df_chunks = np.concatenate([np.arange(0,len(df),300),np.array([len(df)])])

    for idx in range(len(df_chunks)-1):
        ims = df[df_chunks[idx]:df_chunks[idx+1]].progress_apply(lambda x: create_image(x.xcam, x.ycam,
                                                                                        x.qcam, bin_fact, x_width=x_width, y_height=y_height), axis=1)
        filtered_ims = ims.progress_apply(lambda x: fourier_filter(x))
        ims_deconv = []
        for im in tqdm(filtered_ims):
            ims_deconv.append(deconvolution(im,5)[-1])
        stack = np.stack(ims_deconv, axis=0)
        u8_stack = to_uint8_sparse(stack)
        tiff.imwrite(
            f'/media/volume/model_data_2/ridgefinder/images/6+kev_log/6+kev_stack{df_chunks[idx]}.tif',
            u8_stack,
            photometric='minisblack',      # 0 = black, 255 = white
            metadata={'axes': 'ZYX'},      # tells ImageJ it’s a z-stack
            compression='zlib',            # or 'none' / 'jpeg' / 'lzw'
            bigtiff=True if u8_stack.nbytes > 4_000_000_000 else False)

if __name__ == '__main__':
    main()
