import cv2 as cv
import sys
from matplotlib.pyplot import box
import numpy as np
import xml.etree.ElementTree as ET
import os
import tensorflow as tf
import cv2
from pyzbar import pyzbar
import cv2
from pyzbar.pyzbar import decode, ZBarSymbol





class getting_batches:
    def __init__(self):
        pass

    def read_xml(self, xml_address):
        try:
            tree = ET.parse(xml_address)
            root = tree.getroot()
            ret_arr = []

            for obj in root.findall("object"):
                bbox = obj.find("bndbox")
                xmin = int(bbox.find("xmin").text)
                ymin = int(bbox.find("ymin").text)
                xmax = int(bbox.find("xmax").text)
                ymax = int(bbox.find("ymax").text)

                ret_arr.append([xmin, ymin, xmax, ymax])

            # scale all boxes at once
            return ret_arr

        except Exception as e:
            raise Exception(f"XML parsing error: {e}")

    def get_pairs(self):
        x = 0
        folder = r"C:\Users\Azlan\OneDrive\Desktop\StockAnalysisTool\BarcodeDatasets\Dataset1"
        files = os.listdir(folder)

        xml_jpg_dict = {}
        for f in files:
            if f.endswith(".xml"):
                x = x + 1
                name = os.path.splitext(f)[0]
                xml_path = os.path.join(folder, f)

                # find the jpg with the same name
                jpg_file = name + ".jpg"
                jpg_path = os.path.join(folder, jpg_file)

                if jpg_file in files:  # only if jpg exists
                    img = self.load_img_grey_scaled(jpg_path)
                    boxes = self.read_xml(xml_path)

                    xml_jpg_dict[name] = {
                        "box": boxes,   # list of [xmin, ymin, xmax, ymax]
                        "data": img,
                        "original_size": img.shape[:2]
                    }
                #JUST FOR DEBUG TO HAVE A SMALLER DATA SET DEBUG PURPOSE ONLY
                #xml_jpg_dict = dict(list(xml_jpg_dict.items())[:10])
        return xml_jpg_dict


    def load_img_grey_scaled(self, path):
        img = cv.imread(path)
        self.original_size = img.shape[:2]  
        if img is None:
            sys.exit("Could not read the image.")
        return img
    
class pre_processing():
    ##DO NOT SAVE ANYTHING, NO NEED EXCESS RESOURCES WILL JUST BE USED
    def __init__(self):
        pass
    def return_processed_img(self,dict_of_xy,img_size = (600,600)):
        self.img_size = img_size
        dict_of_xy = self.grey_scale_with_resize(dict_of_xy)
        dict_of_xy = self.add_blur(dict_of_xy)
        dict_of_xy = self.add_contrast(dict_of_xy)
        dict_of_xy = self.add_brightness(dict_of_xy)
        dict_of_xy = self.add_otsuThreshold(dict_of_xy)
        dict_of_xy = self.add_sharpening(dict_of_xy)
        #self.show_image(dict_of_xy)
        dict_of_xy = self.normalisingX(dict_of_xy)
        return dict_of_xy
    
    def grey_scale_with_resize(self, dict_of_xy):
        for key, value in dict_of_xy.items():
            img = value['data']
            boxes = value['box']
            if 'original_size' in value:
                orig_h, orig_w = value['original_size']
            else:
                raise Exception("Original size not found in data.")
            gray = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
            gray = cv.resize(gray, self.img_size)
            new_width, new_height = self.img_size
            scale_x = new_width / orig_w
            scale_y = new_height / orig_h
            
            # Scale and normalize bounding boxes
            normalized_boxes = []
            for xmin, ymin, xmax, ymax in boxes:
                # Scale coordinates to new image size
                xmin_scaled = xmin * scale_x
                xmax_scaled = xmax * scale_x
                ymin_scaled = ymin * scale_y
                ymax_scaled = ymax * scale_y
                
                # Normalize to [0, 1] range
                xmin_norm = xmin_scaled / new_width
                xmax_norm = xmax_scaled / new_width
                ymin_norm = ymin_scaled / new_height
                ymax_norm = ymax_scaled / new_height
                
                # Clamp val [0, 1]
                xmin_norm = max(0.0, min(1.0, xmin_norm))
                xmax_norm = max(0.0, min(1.0, xmax_norm))
                ymin_norm = max(0.0, min(1.0, ymin_norm))
                ymax_norm = max(0.0, min(1.0, ymax_norm))
                
                # Ensure min < max
                if xmin_norm >= xmax_norm:
                    xmin_norm, xmax_norm = 0.1, 0.9
                if ymin_norm >= ymax_norm:
                    ymin_norm, ymax_norm = 0.1, 0.9

                normalized_boxes.append([xmin_norm, ymin_norm, xmax_norm, ymax_norm])
            
            value['data'] = gray
            value['box'] = normalized_boxes
        
        return dict_of_xy
    def normalisingX(self, dict_of_xy):
        try:
            for key, value in dict_of_xy.items():
                value['data'] = value['data'] / 255.0 
            return dict_of_xy
        except:
            raise Exception("error with normalisation")
    def Morphological_cleaning(self):
        img = []
        #addd if needed (play to see if increases the accuracy)
        pass
    def add_sharpening(self,dict_of_xy):
        kernel = [[0,-1,0],[-1,5,-1],[0,-1,0]]
        for key,value in dict_of_xy.items():
            value['data'] = cv.filter2D(value['data'],-1,np.array(kernel))
        return dict_of_xy
    def add_blur(self,dict_of_xy):
        for key,value in dict_of_xy.items():
            value['data'] = cv.bilateralFilter(value['data'],9,75,75)
        #removes noise
        return dict_of_xy
    def show_image(self, dict_of_xy):
        for key, value in dict_of_xy.items():
            box = value['box'][0]
            image = value['data']
            (xmin, ymin, xmax, ymax) = map(int, box)#after new normalisation it wont work with the box(as it is now in 0-1 range)
            # Draw bounding box
            cv.rectangle(image, (xmin, ymin), (xmax, ymax), (0, 0, 255), 4)  # bright red, thicker
            cv.imshow("Image with Bounding Box", image)
            cv.waitKey(0)
            cv.destroyAllWindows()

    def add_contrast(self,dict_of_xy):
        kernel = [[0,-1,0],[-1,6,-1],[0,-1,0]]
        for key,value in dict_of_xy.items():
            value['data'] = cv.filter2D(value['data'],-1,np.array(kernel))
        return dict_of_xy
    def add_brightness(self,dict_of_xy):
        kernel = [[0,-1,0],[0,3,0],[0,-1,0]]
        for key,value in dict_of_xy.items():
            value['data'] = cv.filter2D(value['data'],-1,np.array(kernel))
        return dict_of_xy

    def add_otsuThreshold(self,dict_of_xy):
        for key,value in dict_of_xy.items():
            _,value['data'] = cv.threshold(value['data'],0,255,cv.THRESH_BINARY+cv.THRESH_OTSU)
        return dict_of_xy

class identifying_the_barcode:
    def __init__(self,input_shape=(600, 600,1)):
        inputs = tf.keras.Input(shape=input_shape)
        x = tf.keras.layers.Conv2D(32, (3,3), activation='relu', padding='same')(inputs)
        x = tf.keras.layers.MaxPooling2D((2,2))(x)
        x = tf.keras.layers.Conv2D(64, (3,3), activation='relu', padding='same')(x)
        x = tf.keras.layers.MaxPooling2D((2,2))(x)
        x = tf.keras.layers.Conv2D(128, (3,3), activation='relu', padding='same')(x)
        x = tf.keras.layers.MaxPooling2D((2,2))(x)
        x = tf.keras.layers.Conv2D(256, (3,3), activation='relu', padding='same')(x)
        x = tf.keras.layers.GlobalAveragePooling2D()(x)
        x = tf.keras.layers.Dropout(0.5)(x)
        x = tf.keras.layers.Dense(512, activation='relu')(x)
        x = tf.keras.layers.Dropout(0.3)(x)
        outputs = tf.keras.layers.Dense(4, activation='sigmoid')(x)
        
        self.model = tf.keras.Model(inputs, outputs)
        
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
            loss=tf.keras.losses.Huber(delta=0.1),  # More sensitive to small errors as before the gradient not efficiently
            metrics=['mae']  #debug
        )


    def dict_to_arrays(self, dict_data):
        X = []
        y = []
        for v in dict_data.values():
            X.append(v["data"])
            y.append(v["box"][0])  # taking first bbox only
        X = np.expand_dims(np.array(X), axis=-1)  # (N,H,W,1)
        y = np.array(y, dtype=np.float32)
        return X, y

    def train_test(self, dict_data, perc_of_train_test):
        X, y = self.dict_to_arrays(dict_data)
        #attempting to shuffle data as the data set has common barcodes next to each other
        indices = np.arange(len(X))
        np.random.shuffle(indices)
        X, y = X[indices], y[indices]
        
        # Split into train and validation sets
        split_idx = int(len(X) * perc_of_train_test)
        x_train, y_train = X[:split_idx], y[:split_idx]
        x_val, y_val     = X[split_idx:], y[split_idx:]
        
        return (x_train, y_train), (x_val, y_val)

    def model_train(self, dict_data, perc_of_train_test=0.8, batch_size=8):
        (x_train, y_train), (x_val, y_val) = self.train_test(dict_data, perc_of_train_test)

        # sanity checks
        ys = np.array(y_train)

        bs = min(batch_size, len(x_train))
        self.model.fit(
            x_train, y_train,
            batch_size=bs,
            epochs=10,
            validation_data=(x_val, y_val),
            shuffle=True,  # important when bs < len(x_train)
            callbacks=[tf.keras.callbacks.EarlyStopping(
                monitor='val_loss', patience=5, restore_best_weights=True)]
        )
        self.model.save("barcode-model.h5")



#percfectly fine as only 1 input is expected from the user
class predict:
    def __init__(self, model, img_size=(600,600)):
        self.model = model
        self.img_size = img_size
    
    def single_pred(self,path):
        img = self.load_img_grey_scaled(path)
        return self.model_predict(img)

    def load_img_grey_scaled(self, path):
        img = cv.imread(path)
        if img is None:
            sys.exit("Could not read the image.")
        return img

    def preprocess_input(self, img):
        try:
            self.original_size = img.shape[:2] 
        except:
            raise Exception("Error getting original image size.")
        # For a single image (prediction)
        pre = pre_processing() 
        orig_h = img.shape[0]
        orig_w = img.shape[1]
        # Wrap img in dict-like format so pre_processing can handle it
        fake_dict = {"pred": {"data": img, "box": [(0, 0, 0, 0)], "original_size": (orig_h, orig_w)}}
        processed = pre.return_processed_img(fake_dict, (600,600))
        
        # Extract image array back
        img_array = processed["pred"]["data"]
        img_array = np.expand_dims(img_array, axis=(0,-1))  # (1, H, W, 1)
        return img_array

    def model_predict(self, input_data):
        processed_data = self.preprocess_input(input_data)
        predictions = self.model.predict(processed_data)
        self.show_box(input_data, predictions[0])  #prediction
        return self.show_just_barc(input_data, predictions[0])
    def relu(self, x):
        return np.maximum(0, x)
    def show_box(self, image, box):
        image = cv.resize(image, self.img_size)
        box = np.clip(box, 0.0, 1.0)
        H, W = self.img_size
        xmin = int(box[0] * W); ymin = int(box[1] * H)
        xmax = int(box[2] * W); ymax = int(box[3] * H)
        print(f"Predicted box: {xmin},{ymin},{xmax},{ymax}")
        cv.rectangle(image, (xmin, ymin), (xmax, ymax), (255, 0, 0), 4)
        cv.imshow("Image with Bounding Box", image)
        cv.waitKey(0); cv.destroyAllWindows()
    def show_just_barc(self,img,box):
        img = cv.resize(img, self.img_size)
        box = np.clip(box, 0.0, 1.0)
        H, W = self.img_size
        xmin = int(box[0] * W); ymin = int(box[1] * H)
        xmax = int(box[2] * W); ymax = int(box[3] * H)
        cropped_img = img[ymin:ymax, xmin:xmax]
        cv.imshow("Cropped Image", cropped_img)
        cv.waitKey(0); cv.destroyAllWindows()
        return cropped_img


class barcode_decoder:
    def __init__(self):
        print("Barcode decoder initialized.")

    # Sharpening helpers
    def basic_sharpen(self, image):
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        kernel = np.array([[-1, -1, -1],
                           [-1,  9, -1],
                           [-1, -1, -1]])
        return cv2.filter2D(image, -1, kernel)

    def unsharp_mask(self, image, amount=1.5, sigma=1.0):
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(image, (0, 0), sigma)
        sharpened = cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)
        return np.clip(sharpened, 0, 255).astype(np.uint8)

    def laplacian_sharpen(self, image):
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(image, cv2.CV_64F)
        out = image - lap
        return np.clip(out, 0, 255).astype(np.uint8)

    def high_pass_filter(self, image, kernel_size=3):
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        kernel = np.ones((kernel_size, kernel_size), np.float32) / (kernel_size * kernel_size)
        kernel[kernel_size//2, kernel_size//2] -= 1.0
        filtered = cv2.filter2D(image, -1, kernel)
        return np.clip(filtered + 128, 0, 255).astype(np.uint8)

    def adaptive_sharpen(self, image):
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mean = cv2.blur(image, (5, 5))
        sqr_mean = cv2.blur((image.astype(np.float32))**2, (5, 5))
        variance = np.maximum(sqr_mean - (mean.astype(np.float32))**2, 0.0)
        if variance.max() > 0:
            variance /= variance.max()
        kernel = np.array([[-1, -1, -1],
                           [-1,  9, -1],
                           [-1, -1, -1]])
        sharp = cv2.filter2D(image, -1, kernel).astype(np.float32)
        result = image.astype(np.float32) + variance * (sharp - image.astype(np.float32))
        return np.clip(result, 0, 255).astype(np.uint8)

    def edge_enhance(self, image):
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gx = cv2.Sobel(image, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(image, cv2.CV_64F, 0, 1, ksize=3)
        mag = np.sqrt(gx*gx + gy*gy)
        mag = np.clip(mag, 0, 255).astype(np.uint8)
        return cv2.addWeighted(image, 0.7, mag, 0.3, 0)

    def decode(self, cropped_img):
        """Decode barcodes from a cropped image (np.ndarray). Returns list of strings."""
        img0 = cropped_img
        if img0.dtype != np.uint8:
            img0 = np.clip(img0, 0, 255).astype(np.uint8)

        print(f"Cropped image shape: {img0.shape}")
        print(f"Cropped image dtype: {img0.dtype}")
        try:
            print(f"Cropped image min/max values: {img0.min()}, {img0.max()}")
        except Exception:
            pass
        cv2.imwrite("debug_cropped_barcode.jpg", img0)

        def add_quiet_zone(img, border=30, color=255):
            if img.ndim == 2:
                return cv2.copyMakeBorder(img, border, border, border, border, cv2.BORDER_CONSTANT, value=color)
            return cv2.copyMakeBorder(img, border, border, border, border, cv2.BORDER_CONSTANT, value=(color, color, color))

        SUPPORTED = [
            ZBarSymbol.EAN13, ZBarSymbol.EAN8, ZBarSymbol.UPCA, ZBarSymbol.UPCE,
            ZBarSymbol.CODE128, ZBarSymbol.CODE39, ZBarSymbol.CODE93
        ]

        def try_decode(img, label):
            codes = decode(img, symbols=SUPPORTED)
            if not codes:
                return []
            print(f"{label}: {len(codes)} barcode(s) detected")
            out = []
            for c in codes:
                data = c.data.decode('utf-8', errors='ignore')
                t = getattr(c, 'type', 'UNKNOWN')
                print(f"  -> {t}: {data}")
                out.append(data)
            return out

        variants = []
        variants.append((img0, 'original'))
        gray = cv2.cvtColor(img0, cv2.COLOR_BGR2GRAY) if img0.ndim == 3 else img0
        variants.append((gray, 'gray'))
        try:
            clahe = cv2.createCLAHE(2.0, (8, 8))
            variants.append((clahe.apply(gray), 'clahe'))
        except Exception:
            pass
        try:
            _, otsu = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            variants.append((otsu, 'otsu'))
            _, otsu_i = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
            variants.append((otsu_i, 'otsu_inv'))
            adapt = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, 31, 5)
            variants.append((adapt, 'adaptive_mean'))
            adaptg = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5)
            variants.append((adaptg, 'adaptive_gaussian'))
        except Exception:
            pass
        variants.append((cv2.bitwise_not(gray), 'invert_gray'))

        try:
            variants.append((self.basic_sharpen(img0), 'basic_sharpen'))
            variants.append((self.unsharp_mask(img0), 'unsharp_mask'))
            variants.append((self.laplacian_sharpen(img0), 'laplacian'))
            variants.append((self.high_pass_filter(img0), 'high_pass'))
            variants.append((self.adaptive_sharpen(img0), 'adaptive'))
            variants.append((self.edge_enhance(img0), 'edge_enhance'))
        except Exception as e:
            print(f"Sharpening setup error: {e}")

        paddings = [0, 20, 40]
        scales = [1.0, 1.5, 2.0, 3.0]
        rotations = [0, 90, 180, 270]
        results = []

        for vimg, name in variants:
            if results:
                break
            base = vimg
            if base.dtype != np.uint8:
                base = np.clip(base, 0, 255).astype(np.uint8)
            for pad in paddings:
                if results:
                    break
                padded = add_quiet_zone(base, pad)
                for s in scales:
                    if results:
                        break
                    if s != 1.0:
                        h, w = padded.shape[:2]
                        resized = cv2.resize(padded, (int(w*s), int(h*s)), interpolation=cv2.INTER_CUBIC)
                    else:
                        resized = padded
                    for ang in rotations:
                        if results:
                            break
                        if ang == 0:
                            imgv = resized
                        elif ang == 90:
                            imgv = cv2.rotate(resized, cv2.ROTATE_90_CLOCKWISE)
                        elif ang == 180:
                            imgv = cv2.rotate(resized, cv2.ROTATE_180)
                        else:
                            imgv = cv2.rotate(resized, cv2.ROTATE_90_COUNTERCLOCKWISE)
                        label = f"{name} | pad={pad} | scale={s} | rot={ang}"
                        decoded = try_decode(imgv, label)
                        if decoded:
                            results.extend(decoded)
                            break

        if not results:
            print("No barcodes detected after exhaustive preprocessing (padding, scaling, rotation, sharpening)")
        return results



batch = getting_batches()
batch_dict= batch.get_pairs()

pre = pre_processing()
output = pre.return_processed_img(batch_dict)

model_path = "barcode-model.h5"   # directory or .h5 file


if os.path.exists(model_path):
    print("loading old model")
    model = tf.keras.models.load_model(model_path)
    print(model.summary())
else:
    print("No existing model found.")
    print("Loading existing model...")
    model = identifying_the_barcode()
    model.model_train(output,batch_size = 8)

pred = predict(model)
predict_ed = pred.single_pred(r'C:\Users\Azlan\OneDrive\Desktop\StockAnalysisTool\BarcodeDatasets\Dataset2\Foto(312).jpg')
barcode_decoder_init = barcode_decoder()
decode = barcode_decoder_init.decode(predict_ed)
print(decode)