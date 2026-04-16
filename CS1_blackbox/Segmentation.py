


import numpy as np
import supervision as sv
from EmuasServer_interface import  read_image_from_url, get_TimeStamp
from Detection import detect_object, download_model
from FeatureExtraction_Image import get_imageQuality_fast, check_image_quality
from FeatureExtraction_Object import get_intensityfeatures, get_shapefeatures
from FeatureAnalysis import add_lda_columns
import cv2
import pandas as pd
import time
from segment_anything import sam_model_registry, SamPredictor
import torch
from underwater_enhance_cpu import UnderwaterEnhancerCPU

def init_sam(model_url, verbose=False):
    CHECKPOINT_PATH=download_model(model_url)
    
    DEVICE = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    MODEL_TYPE = "vit_h"
    if verbose:
        print(DEVICE)
    sam = sam_model_registry[MODEL_TYPE](checkpoint=CHECKPOINT_PATH).to(device=DEVICE)

    mask_predictor = SamPredictor(sam)
    return mask_predictor
    
def segment(image, image_display, mask_predictor, boxes, verbose):
    
    mask_predictor.set_image(image) # test between brg and rgb
    mycutoutImageList=[]
 


    for box in boxes:
        if verbose:
            print(box)
        sam_result = mask_predictor.predict(
        box=box,
        multimask_output=True)
       
        height, width, channels =image_display.shape
        cutoutImage = image_display.copy()
        
        #pick the best mask
        bestmaskindex=np.argmax(sam_result[1])
        mask = sam_result[0][bestmaskindex]
        cutoutImage[~mask] = (255, 255, 255)
        cutoutImage =cutoutImage[box[1]:box[3], box[0]:box[2]]
        mycutoutImageList.append(cutoutImage)
    
        if verbose:
            box_annotator = sv.BoxAnnotator(color_lookup = sv.ColorLookup.INDEX,thickness=30)
            mask_annotator = sv.MaskAnnotator(color_lookup = sv.ColorLookup.INDEX)
    
    
            detections = sv.Detections(
            xyxy=sv.mask_to_xyxy(masks=sam_result[0]),
            mask=sam_result[0])
    
            detections = detections[detections.area == np.max(detections.area)]

            source_image = box_annotator.annotate(scene=image_display.copy(), detections=detections)
            segmented_image = mask_annotator.annotate(scene=image_display.copy(), detections=detections)
    
            sv.plot_images_grid(
            images=[source_image, segmented_image,cutoutImage],
            grid_size=(1,3),
            titles=['source image with box', 'segmented image','shape']
            )
    segmentedboxes=mycutoutImageList
    return segmentedboxes


def full_process_url(image_url, yoloWeights, CHECKPOINT_PATH, confidence, iou, verbose=False):
    start_time = time.time()
    df = pd.DataFrame()
    timestamp = get_TimeStamp(image_url)

    
    image_bgr = read_image_from_url(image_url)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    quality = get_imageQuality_fast(image_rgb)
    flag = check_image_quality(uism=quality['UISM'], uiconm=quality['UIConM'], uciqe=quality['UCIQE'])
    boxes, classnames, confidences = detect_object(yoloWeights, image_rgb, confidence, iou, verbose)

    
    listsegmented = None
    if boxes:
        listsegmented = segment(image_rgb, image_bgr, CHECKPOINT_PATH, boxes, verbose)
   
    threshold = 255
    if listsegmented:
        for i, segmentedbox in enumerate(listsegmented):
           

            image_gray = cv2.cvtColor(segmentedbox, cv2.COLOR_RGB2GRAY)
            mask = (image_gray < threshold).astype(int)
            mask = mask.astype(np.uint8)
            intensity_features = get_intensityfeatures(segmentedbox,mask, verbose)

            
            shape_features = get_shapefeatures(mask, verbose)

            
            new_row = {
                'ImageURL': image_url,
                'TimeStamp': timestamp,
                'UCIQE': quality['UCIQE'],
                'UISM': quality['UISM'],
                'UIConM': quality['UIConM'],
                'Good_Quality_Flag': flag,
                'Species': classnames[i] if i < len(classnames) else "Unknown",
                'Confidence': confidences[i] if i < len(confidences) else 0,
                'area': shape_features['area'],
                'shapefactorE': shape_features['shapefactorE'],
                'length': shape_features['length'],
                'width': shape_features['width'],
                'shapefactorF': shape_features['shapefactorF'],
                'contour': shape_features['contour'],
                'box': boxes[i], 
                'mean_color_R': intensity_features['mean_color_R'],
                'mean_color_G': intensity_features['mean_color_G'],
                'mean_color_B': intensity_features['mean_color_B'],


                'std_color_R': intensity_features['std_color_R'],
                'std_color_G': intensity_features['std_color_G'],
                'std_color_B': intensity_features['std_color_B'],


                'mean_H': intensity_features['mean_H'],
                'mean_S': intensity_features['mean_S'],
                'mean_V': intensity_features['mean_V'],  


                'dominant_color_RGB': intensity_features['dominant_color_RGB'],
                'dominant_hue': intensity_features['dominant_hue'],


                'mean_rgb_global': intensity_features['mean_rgb_global']
    
            }

            
            for j, efd_val in enumerate(shape_features):
                if f'efd_{j+1}' in shape_features:
                    new_row[f'efd_{j+1}'] = shape_features[f'efd_{j+1}']

            
            for j, har_val in enumerate(intensity_features):
                if f'haralick_{j+1}' in intensity_features:
                    new_row[f'haralick_{j+1}'] = intensity_features[f'haralick_{j+1}']

            if verbose:
                print(i, new_row)
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

    
    if not boxes:
        new_row = {
            'ImageURL': image_url,
            'TimeStamp': timestamp,
            'UCIQE': quality['UCIQE'],
            'UISM': quality['UISM'],
            'UIConM': quality['UIConM'],
            'Good_Quality_Flag': flag,
            'Species': "None",
        }
        if verbose:
                print(new_row)
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    
    end_time = time.time()
    process_time = end_time - start_time 
    df['process_time'] = process_time
    print(process_time)
    return df


def read_image_from_path(image_path) :
    
   
    if not cv2.haveImageReader(image_path):
        raise FileNotFoundError(
            f"Le fichier '{image_path}' n'existe pas ou n'est pas un format d'image supporté par OpenCV."
        )

    
    image_bgr = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise cv2.error(
            f"Échec de la lecture de l'image '{image_path}'. Vérifiez le format ou la corruption du fichier."
        )

    return image_bgr  
    
def AIES_MAC_imagepath(image_path, yoloWeights, CHECKPOINT_PATH, confidence, iou, features, ldamodel, scaler, verbose=False):
    start_time = time.time()
    df = pd.DataFrame()
    timestamp = get_TimeStamp(image_path)

    
    image_bgr = read_image_from_path(image_path)
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    quality = get_imageQuality_fast(image_rgb)
    flag = check_image_quality(uism=quality['UISM'], uiconm=quality['UIConM'], uciqe=quality['UCIQE'])
    boxes, classnames, confidences = detect_object(yoloWeights, image_rgb, confidence, iou, verbose)

    
    listsegmented = None
    if boxes:
        listsegmented = segment(image_rgb, image_bgr, CHECKPOINT_PATH, boxes, verbose)
   
    threshold = 255
    enhancer = UnderwaterEnhancerCPU(mode='gentle')
    if listsegmented:
        for i, segmentedbox in enumerate(listsegmented):
           

            image_gray = cv2.cvtColor(segmentedbox, cv2.COLOR_RGB2GRAY)
            mask = (image_gray < threshold).astype(int)
            mask = mask.astype(np.uint8)
            intensity_features = get_intensityfeatures(segmentedbox,mask, verbose)

            
            shape_features = get_shapefeatures(mask, verbose)

            
            new_row = {
                'ImageURL': image_path,
                'TimeStamp': timestamp,
                'UCIQE': quality['UCIQE'],
                'UISM': quality['UISM'],
                'UIConM': quality['UIConM'],
                'Good_Quality_Flag': flag,
                'Species': classnames[i] if i < len(classnames) else "Unknown",
                'Confidence': confidences[i] if i < len(confidences) else 0,
                'area': shape_features['area'],
                'shapefactorE': shape_features['shapefactorE'],
                'length': shape_features['length'],
                'width': shape_features['width'],
                'shapefactorF': shape_features['shapefactorF'],
                'contour': shape_features['contour'],
                'box': boxes[i], 
                'mean_color_R': intensity_features['mean_color_R'],
                'mean_color_G': intensity_features['mean_color_G'],
                'mean_color_B': intensity_features['mean_color_B'],


                'std_color_R': intensity_features['std_color_R'],
                'std_color_G': intensity_features['std_color_G'],
                'std_color_B': intensity_features['std_color_B'],


                'mean_H': intensity_features['mean_H'],
                'mean_S': intensity_features['mean_S'],
                'mean_V': intensity_features['mean_V'],  


                'dominant_color_RGB': intensity_features['dominant_color_RGB'],
                'dominant_hue': intensity_features['dominant_hue'],


                'mean_rgb_global': intensity_features['mean_rgb_global']
    
            }

            
            for j, efd_val in enumerate(shape_features):
                if f'efd_{j+1}' in shape_features:
                    new_row[f'efd_{j+1}'] = shape_features[f'efd_{j+1}']

            
            for j, har_val in enumerate(intensity_features):
                if f'haralick_{j+1}' in intensity_features:
                    new_row[f'haralick_{j+1}'] = intensity_features[f'haralick_{j+1}']

            box = boxes[i]
            raw_crop = image_bgr[box[1]:box[3], box[0]:box[2]]
            enhanced_crop = enhancer.enhance_frame(raw_crop)
            enh_intensity = get_intensityfeatures(enhanced_crop, mask, False)
            for key in ['mean_color_R', 'mean_color_G', 'mean_color_B',
                        'std_color_R', 'std_color_G', 'std_color_B',
                        'mean_H', 'mean_S', 'mean_V',
                        'dominant_hue', 'mean_rgb_global']:
                new_row[f'enh_{key}'] = enh_intensity[key]
            for j in range(1, 14):
                new_row[f'enh_haralick_{j}'] = enh_intensity[f'haralick_{j}']

            if verbose:
                print(i, new_row)
            df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

    
    if not boxes:
        new_row = {
            'ImageURL': image_path,
            'TimeStamp': timestamp,
            'UCIQE': quality['UCIQE'],
            'UISM': quality['UISM'],
            'UIConM': quality['UIConM'],
            'Good_Quality_Flag': flag,
            'Species': "None",
        }
        if verbose:
                print(new_row)
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)
    
    end_time = time.time()
    process_time = end_time - start_time 
    df['process_time'] = process_time
    print(process_time)
    df=add_lda_columns(df, features, ldamodel, scaler)
    return df
