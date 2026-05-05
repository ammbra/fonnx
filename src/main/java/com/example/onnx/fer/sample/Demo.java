package com.example.onnx.fer.sample;

import com.example.onnx.fer.application.FERInference;
import com.example.onnx.fer.infrastructure.math.DescendingRankingStrategy;
import com.example.onnx.fer.infrastructure.in.RankingStrategy;

import javax.imageio.ImageIO;
import javax.swing.*;
import java.awt.*;
import java.awt.event.MouseAdapter;
import java.awt.event.MouseEvent;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.net.URISyntaxException;
import java.net.URL;
import java.nio.file.*;
import java.util.ArrayList;
import java.util.Comparator;
import java.util.List;
import java.util.logging.Level;
import java.util.logging.Logger;

public class Demo {

    static final String[] EMOTIONS = {
            "neutral", "happiness", "surprise", "sadness",
            "anger", "disgust", "fear", "contempt"
    };

    private static final Logger logger = Logger.getLogger(Demo.class.getName());
    private static final int MAX_SELECTIONS = 6;
    private static final int MAX_THUMBNAILS = 12;
    private static final String BASE_PATH = "/onnx/fer/";
    public static final String EMPTY_STRING = "";
    public static final String RED_ERROR_SPAN = "<span style='color:red'>Error!</span>";

    private final SelectionController selectionController;
    private final ResultFormatter resultFormatter;
    private final FERInference inference;
    private JFrame frame;
    private JLabel[] imageLabels;
    private JLabel[] resultLabels;

    private Demo() {
        this.inference = new FERInference();
        this.selectionController = new SelectionController(MAX_SELECTIONS);
        RankingStrategy rankingStrategy = new DescendingRankingStrategy();
        this.resultFormatter = new ResultFormatter(EMOTIONS, rankingStrategy);
    }

    public static void main(String[] args) throws IOException, URISyntaxException {
        new Demo().buildGui();
    }

    private void buildGui() throws IOException, URISyntaxException {
        frame = new JFrame("Facial Expression Recognition - CoreML Demo");
        frame.setDefaultCloseOperation(JFrame.EXIT_ON_CLOSE);
        frame.setLayout(new BorderLayout(10, 10));
        JPanel bigPanel = new JPanel(new GridLayout(2, 3, 10, 10));
        imageLabels = new JLabel[MAX_SELECTIONS];
        resultLabels = new JLabel[MAX_SELECTIONS];
        for (int index = 0; index < MAX_SELECTIONS; index++) {
            JPanel slot = new JPanel(new BorderLayout());
            imageLabels[index] = new JLabel("Empty", SwingConstants.CENTER);
            imageLabels[index].setPreferredSize(new Dimension(300, 300));
            imageLabels[index].setBorder(BorderFactory.createLineBorder(Color.LIGHT_GRAY));
            resultLabels[index] = new JLabel(EMPTY_STRING, SwingConstants.CENTER);
            slot.add(imageLabels[index], BorderLayout.CENTER);
            slot.add(resultLabels[index], BorderLayout.SOUTH);
            bigPanel.add(slot);
        }

        JPanel thumbPanel = new JPanel(new FlowLayout());
        thumbPanel.setBorder(BorderFactory.createTitledBorder("Select memes (max 6)"));
        List<URL> pngUrls = loadResourcePngs();
        for (int index = 0; index < Math.min(MAX_THUMBNAILS, pngUrls.size()); index++) {
            URL url = pngUrls.get(index);
            BufferedImage image = ImageIO.read(url);
            Image scaled = image.getScaledInstance(80, 80, Image.SCALE_SMOOTH);
            JLabel thumb = createThumbnailLabel(scaled, url, image);
            thumbPanel.add(thumb);
        }

        JButton analyzeButton = new JButton("Analyze");
        analyzeButton.addActionListener(_ -> handleAnalyzeAction(analyzeButton));
        JPanel southPanel = new JPanel();
        southPanel.add(analyzeButton);

        frame.add(thumbPanel, BorderLayout.NORTH);
        frame.add(bigPanel, BorderLayout.CENTER);
        frame.add(southPanel, BorderLayout.SOUTH);
        frame.pack();
        frame.setLocationRelativeTo(null);
        frame.setVisible(true);
        frame.getRootPane().setDefaultButton(analyzeButton);
    }

    private void handleAnalyzeAction(JButton analyzeButton) {
        if (analyzeButton.getText().equals("Analyze")) {
            if (selectionController.isEmpty()) {
                JOptionPane.showMessageDialog(frame, "Please choose at least one meme!");
                return;
            }
            analyzeSelection(analyzeButton);
            return;
        }
        if (analyzeButton.getText().equals("Restart")) {
            restartAnalysis(analyzeButton);
        }
    }

    private JLabel createThumbnailLabel(Image scaled, URL url, BufferedImage image) {
        JLabel thumb = new JLabel(new ImageIcon(scaled));
        thumb.setBorder(BorderFactory.createLineBorder(Color.GRAY));
        thumb.setCursor(Cursor.getPredefinedCursor(Cursor.HAND_CURSOR));
        thumb.addMouseListener(new MouseAdapter() {
            @Override
            public void mousePressed(MouseEvent event) {
                if (selectionController.choose(url)) {
                    int index = selectionController.selectedUrls().size() - 1;
                    imageLabels[index].setIcon(new ImageIcon(image.getScaledInstance(300, 300, Image.SCALE_SMOOTH)));
                    imageLabels[index].setText(EMPTY_STRING);
                    resultLabels[index].setText(EMPTY_STRING);
                    logger.info("Thumbnail selected: %s".formatted(url));
                }
            }
        });
        return thumb;
    }

    private List<URL> loadResourcePngs() throws IOException, URISyntaxException {
        List<URL> urls = new ArrayList<>();
        URL dirUrl = Demo.class.getResource(BASE_PATH);
        if (dirUrl == null) {
            return urls;
        }
        if (dirUrl.getProtocol().equals("file")) {
            Path dirPath = Paths.get(dirUrl.toURI());
            try (DirectoryStream<Path> stream = Files.newDirectoryStream(dirPath, "*.png")) {
                for (Path path : stream) {
                    urls.add(path.toUri().toURL());
                }
            }
        } else if (dirUrl.getProtocol().equals("jar")) {
            String jarPath = dirUrl.getPath().substring(5, dirUrl.getPath().indexOf("!"));
            try (FileSystem fileSystem = FileSystems.newFileSystem(Paths.get(jarPath), (ClassLoader) null)) {
                Path dirPath = fileSystem.getPath(BASE_PATH);
                try (DirectoryStream<Path> stream = Files.newDirectoryStream(dirPath, "*.png")) {
                    for (Path path : stream) {
                        urls.add(path.toUri().toURL());
                    }
                }
            }
        }
        urls.sort(Comparator.comparing(URL::toString));
        logger.info("Loaded %s PNG thumbnails from resources.".formatted(urls.size()));
        return urls;
    }

    private void analyzeSelection(JButton analyzeButton) {
        analyzeButton.setEnabled(false);
        long initStartTime = System.nanoTime();
        long initTime = 0;
        long totalInferenceTime = 0;
        try (var arena = Arena.ofConfined()) {
            var inferenceSession = inference.prepareSession(arena);
            long initEndTime = System.nanoTime();
            initTime = (initEndTime - initStartTime) / 1000000;
            for (int index = 0; index < selectionController.selectedUrls().size(); index++) {
                URL url = selectionController.selectedUrls().get(index);
                String result = "<html>%s</html>";
                try {
                    long inferenceStart = System.nanoTime();
                    float[] probabilities = inference.analyzeImage(arena, inferenceSession, url);
                    long inferenceEnd = System.nanoTime();
                    long inferenceTime = (inferenceEnd - inferenceStart) / 1000000;
                    totalInferenceTime += inferenceTime;
                    logger.info("Finished inference for image %d in %d ms".formatted(index + 1, inferenceTime));
                    String topThree = resultFormatter.formatTop(probabilities, 3);
                    resultLabels[index].setText(result.formatted(topThree));
                    frame.repaint();
                } catch (Exception exception) {
                    logger.log(Level.SEVERE, "Error occurred when evaluating images", exception);
                    resultLabels[index].setText(result.formatted(RED_ERROR_SPAN));
                }
            }
        } catch (Exception initException) {
            logger.log(Level.SEVERE, "Failed to initialize inference resources", initException);
        } finally {
            logger.info("Total time initializing ORT: %d ms".formatted(initTime));
            logger.info("Total inference time: %d ms for %d images".formatted(totalInferenceTime, selectionController.selectedUrls().size()));
            analyzeButton.setEnabled(true);
            analyzeButton.setText("Restart");
            logger.info("=== FER analysis complete ===");
        }
    }

    private void restartAnalysis(JButton analyzeButton) {
        selectionController.reset();
        for (int index = 0; index < MAX_SELECTIONS; index++) {
            imageLabels[index].setIcon(null);
            imageLabels[index].setText("Empty");
            resultLabels[index].setText(EMPTY_STRING);
        }
        analyzeButton.setText("Analyze");
        frame.repaint();
    }
}
