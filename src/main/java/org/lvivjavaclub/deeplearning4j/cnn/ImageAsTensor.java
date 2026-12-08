package org.lvivjavaclub.deeplearning4j.cnn;

import org.datavec.image.loader.NativeImageLoader;
import org.nd4j.linalg.api.ndarray.INDArray;

import java.io.File;
import java.util.Arrays;

public class ImageAsTensor {

    public static void main(String[] args) throws Exception {

        NativeImageLoader loader =
                new NativeImageLoader(32, 32, 3);

        INDArray image = loader.asMatrix(
                new File("src/main/resources/dataset/catvnoncat/test/cat/0.jpg")
        );

        System.out.println("Image shape:");
        System.out.println(Arrays.toString(image.shape()));

        System.out.println("Maximum pixel value:");
        System.out.println(image.maxNumber());

        // Normalize pixels
        image.divi(255.0);

        System.out.println("Normalized maximum:");
        System.out.println(image.maxNumber());

        System.out.println("First pixel, first channel:");
        System.out.println(image.getDouble(0, 0, 0, 0));
    }
}