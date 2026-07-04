import pandas as pd
import numpy as np
import scipy as sp
from skimage.restoration import richardson_lucy
from glob import glob
import tifffile as tiff
from tqdm import tqdm
tqdm.pandas()

def create_image(x,y,q,bin_factor, x_width, y_height):
    """
    Given charge coordinates, intensity, binning factor, and image dimensions create an image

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

def gkern(gx,gy,x0,y0,sigx,sigy):
    """
    Create a 2-dimensional Gaussian kernel with specified shape, origin, and sigma

    Parameters
    ----------
    gx : float
        x-dimension of Gaussian kernel
    gy : float
        y-dimension of Gaussian kernel
    x0 : float
        x-coordinate of Gaussian peak
    y0 : float
        y-coordinate of Gaussian peak
    sigx : float
        Sigma in x
    sigy : float
        Sigma in y

    Returns
    -------
    kernel/np.sum(kernel) : array_like
        Normalized 2-dimensional Gaussian kernel
    """ 
    axx = np.linspace(x0-(gx - 1) / 2., x0+(gx - 1) / 2., gx)
    axy = np.linspace(y0-(gy - 1) / 2., y0+(gy - 1) / 2., gy)
    gaussx = np.exp(-0.5 * np.square(axx - x0) / np.square(sigx))
    gaussy = np.exp(-0.5 * np.square(axy - y0) / np.square(sigy))
    kernel = np.outer(gaussy, gaussx)
    return kernel/np.sum(kernel)

def fourier_filter(im, sigx = 50,sigy = 50):
    """
    Fourier filter an image using a Gaussian kernel

    Parameters
    ----------
    im : array_like
        Image to be filtered in the form of a 2-dimensional array
    sigx : int, optional
        x sigma of the Gaussian kernel, by default 50
    sigy : int, optional
        y sigma of the Gaussian kernel, by default 50

    Returns
    -------
    new_im : array_like
        Fourier filtered image
    """ 
    ft = sp.fft.fft2(im)
    ft = sp.fft.fftshift(ft)
    gk = gkern(im.shape[1],im.shape[0],im.shape[1]/2,im.shape[0]/2,sigx,sigy)
    int_im = sp.fftpack.ifftshift(ft*gk)
    new_im = np.abs(sp.fftpack.ifft2(int_im).real)
    return new_im

def deconvolution(im, num_iter=2, sigx=10, sigy=10,):
    """
    Perform 5 iterations Richardson-Lucy deconvolution on an image

    Parameters
    ----------
    im : array_like
        Image to be filtered in the form of a 2-dimensional array
    num_iter : int, optional
        Number of times 5 iterations of Richardson-Lucy deconvolution is performed, by default 2
    sigx : int, optional
        x sigma of the Gaussian kernel deconvolution is performed with, by default 10
    sigy : int, optional
        y sigma of the Gaussian kernel deconvolution is performed with, by default 10

    Returns
    -------
    im_list : array_like
        List of deconvolved images, the last element is the image that has had the full number of deconvolution iterations performed on it
    """  
    psf = gkern(im.shape[1],im.shape[0],0,0,sigx,sigy)
    im_list = [im]
    for i in range(num_iter):
        temp_im = richardson_lucy(im_list[i], psf, num_iter=5, clip=False)
        im_list.append(temp_im)
    return im_list

def crop_images(im, threshold):
    """
    Crop images to contain only the area where intensity is above a threshold value

    Parameters
    ----------
    im : array_like
        Image to be cropped in the form of a 2-dimensional array
    threshold : float
        Threshold value, image intensity below this value is set to 0

    Returns
    -------
    cropped_im : array_like
        Shape of the cropped image
    x : array_like
        x-coordinates above the threshold
    y : array_like
        y-coordinates above the threshold
    """    
    im[im< threshold] = 0
    y,x = np.where(im > 0)
    intensity = im[y,x]
    cropped_im = im[y.min():y.max(),x.min():x.max()]
    return cropped_im,y,x

def uncrop_ims(x,y,cropped_im,x_width,y_height):
    """
    Uncrop a cropped image using the image coordinates, the shape of the cropped image, and the shape of to convert the image to.
    All pixels that do not have an image coordinate are 0.

    Parameters
    ----------
    x : array_like
        x-coordinates of image with an value greater than 0
    y : array_like
        y-coordinates of image with an value greater than 0
    cropped_im : array_like
        Shape of the cropped image
    x_width : int
        x-dimension of uncropped image
    y_height : int
        y-dimension of uncropped image

    Returns
    -------
    im : array_like
        Uncropped image
    """    
    ymin = np.zeros((y.min(),cropped_im.shape[1]))
    ymax = np.zeros((y_height-y.max(),cropped_im.shape[1]))
    xmin = np.zeros((y_height,x.min()))
    xmax = np.zeros((y_height,x_width-x.max()))
    im = np.concatenate((xmin,np.concatenate((ymin,cropped_im,ymax),axis=0),xmax),axis=1)
    return im

def process_ims(im,iter,thresh,x_width,y_height):
    """
    Perform image processing, Fourier filtering and Richardson-Lucy deconvolution.
    Images are cropped before deconvolution to reduce processing time.

    Parameters
    ----------
    im : array_like
        Image to be processed in the form of a 2-dimensional array
    iter : int
        Number of times 5 iterations of Richardson-Lucy deconvolution are performed
    thresh : float
        Threshold value, image intensity below this value is set to 0
    x_width : int
        x-dimension of uncropped image
    y_height : int
        y-dimension of uncropped image

    Returns
    -------
    uncropped : array_like
        Processed image in the form of a 2-dimensional array
    """    
    filtered_im = fourier_filter(im)
    cropped_im,y,x = crop_images(filtered_im,thresh)
    deconv = deconvolution(cropped_im,iter)
    uncropped = uncrop_ims(x,y,deconv[-1],x_width,y_height)
    return uncropped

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

x_width = 2048
y_height = 1152
bin_fact = 1
scale_factor = (x_width//bin_fact)/8
shiftx = x_width//bin_fact/2
shifty = y_height//bin_fact/2

def main():
    df = read_in_df('/media/volume/evaluation_data/evaluation/monodirectional_processed*')

    # split dataframe indices to make image stacks, size of stacks is dependent on processing power
    df_index = np.array_split(df.index.to_numpy(), 500) 
    num = 2 # number of times 5 iterations of Richardson-Lucy deconvolution are performed
    thresh = 1e-12 # image threshold value, image intensity below this value is set to 0

    for i,idx in enumerate(df_index):
        # create images
        ims = df.loc[idx].progress_apply(lambda x: np.log10(create_image(x.xcam,x.ycam,x.qcam,bin_fact,
                                                                         x_width=x_width,y_height=y_height)+1), axis=1)
        # process images
        processed_ims = ims.progress_apply(lambda x: process_ims(x,num,thresh))

        # turn series into stacked arrays
        stack = np.stack(processed_ims, axis=0)

        # convert images to 8-bit greyscale
        u8_stack = to_uint8_sparse(stack)

        # save image stacks as tiff files
        tiff.imwrite(
                    f'/media/volume/evaluation_data/ridgefinder/datasets/eval_ims_10iter_log/stack_{i}.tif',
                    u8_stack,
                    photometric='minisblack',      # 0 = black, 255 = white
                    metadata={'axes': 'ZYX'},      # tells ImageJ it’s a z-stack
                    compression='zlib',            # or 'none' / 'jpeg' / 'lzw'
                    bigtiff=True if u8_stack.nbytes > 4_000_000_000 else False)

if __name__ == '__main__':
    main()
