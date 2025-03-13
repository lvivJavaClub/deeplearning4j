package org.lvivjavaclub.deeplearning4j;

import org.datavec.api.io.labels.ParentPathLabelGenerator;
import org.datavec.api.split.FileSplit;
import org.datavec.image.recordreader.ImageRecordReader;
import org.deeplearning4j.datasets.datavec.RecordReaderDataSetIterator;
import org.deeplearning4j.datasets.iterator.CombinedPreProcessor;
import org.nd4j.linalg.dataset.api.DataSetPreProcessor;
import org.nd4j.linalg.dataset.api.iterator.DataSetIterator;
import org.nd4j.linalg.dataset.api.preprocessor.ImageFlatteningDataSetPreProcessor;
import org.nd4j.linalg.dataset.api.preprocessor.ImagePreProcessingScaler;

import java.io.File;
import java.util.Random;

public class ImageDataLoader {

    public static DataSetIterator loadData(String datasetPath, int batchSize, int height, int width, int channels) throws Exception {
        File file = new File(datasetPath);
        FileSplit fileSplit = new FileSplit(file, new String[]{"jpg", "png"}, new Random(123));

        ParentPathLabelGenerator labelMaker = new ParentPathLabelGenerator();
        ImageRecordReader recordReader = new ImageRecordReader(height, width, channels, labelMaker);
        recordReader.initialize(fileSplit);

        DataSetIterator dataIter = new RecordReaderDataSetIterator(recordReader, batchSize, 1, 2);
        DataSetPreProcessor preProcessor = new CombinedPreProcessor.Builder()
                .addPreProcessor(new ImagePreProcessingScaler(0, 1))
                .addPreProcessor(new ImageFlatteningDataSetPreProcessor())
                .build();
        dataIter.setPreProcessor(preProcessor);

        return dataIter;
    }
}

