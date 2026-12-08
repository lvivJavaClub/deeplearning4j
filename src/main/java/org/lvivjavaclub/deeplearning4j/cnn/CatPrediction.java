package org.lvivjavaclub.deeplearning4j.cnn;

import org.datavec.image.loader.NativeImageLoader;
import org.deeplearning4j.nn.multilayer.MultiLayerNetwork;
import org.deeplearning4j.util.ModelSerializer;
import org.nd4j.linalg.api.ndarray.INDArray;
import org.nd4j.linalg.dataset.api.preprocessor.ImagePreProcessingScaler;

import java.io.File;

public class CatPrediction {

    public static void main(String[] args) throws Exception {

        MultiLayerNetwork model =
                ModelSerializer.restoreMultiLayerNetwork(
                        new File("src/main/resources/models/cnn-cat-classifier.zip")
                );

        String imagePath = args.length > 0
                ? args[0]
                : "src/main/resources/dataset/catvnoncat/test/cat/6.jpg";

        NativeImageLoader loader =
                new NativeImageLoader(
                        CatClassifier.HEIGHT,
                        CatClassifier.WIDTH,
                        CatClassifier.CHANNELS
                );

        INDArray image = loader.asMatrix(
                new File(imagePath)
        );

        // Apply the same normalization as during training.
        new ImagePreProcessingScaler(0, 1)
                .transform(image);

        // Forward pass only
        INDArray output = model.output(image, false);

        double catProbability = output.getDouble(0, 0);
        double noCatProbability = output.getDouble(0, 1);

        System.out.printf(
                "Cat: %.2f%%%n",
                catProbability * 100
        );

        System.out.printf(
                "No cat: %.2f%%%n",
                noCatProbability * 100
        );

        String prediction = catProbability >= noCatProbability
                ? "CAT"
                : "NO CAT";

        System.out.println(
                "Prediction: " + prediction
        );
    }
}