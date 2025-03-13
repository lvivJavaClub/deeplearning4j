package org.lvivjavaclub.deeplearning4j;

import org.datavec.image.loader.NativeImageLoader;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.util.ModelSerializer;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.api.preprocessor.VGG16ImagePreProcessor;

import java.io.File;
import java.io.IOException;

public class CanVsNonCatApplication {


    public static void main(String[] args) throws IOException {
        MultiLayerNetwork model = ModelSerializer.restoreMultiLayerNetwork(new File("src/main/resources/models/cat_model.zip"));
        String imagePath = "src/main/resources/dataset/catvnoncat/test/non-cat/13.jpg";
        NativeImageLoader imageLoader = new NativeImageLoader(64, 64, 3);
        INDArray image = imageLoader.asMatrix(imagePath);
        VGG16ImagePreProcessor imagePreProcessor = new VGG16ImagePreProcessor();
        imagePreProcessor.transform(image);

        image = image.reshape(1, 64 * 64 * 3);
        INDArray prediction = model.output(image);

        double probability = prediction.getDouble(0);

        // Print result
        System.out.println("Predicted Probability: " + probability);
        System.out.println(probability > 0.5 ? "Cat 🐱" : "Non-Cat ❌");
    }
}
