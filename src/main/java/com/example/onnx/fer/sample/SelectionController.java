package com.example.onnx.fer.sample;

import java.net.URL;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;

public class SelectionController {

    private final int maxSelections;
    private final List<URL> selectedUrls = new ArrayList<>();

    public SelectionController(int maxSelections) {
        this.maxSelections = maxSelections;
    }

    public boolean choose(URL url) {
        if (selectedUrls.size() >= maxSelections || selectedUrls.contains(url)) {
            return false;
        }
        selectedUrls.add(url);
        return true;
    }

    public void reset() {
        selectedUrls.clear();
    }

    public List<URL> selectedUrls() {
        return Collections.unmodifiableList(selectedUrls);
    }

    public boolean isEmpty() {
        return selectedUrls.isEmpty();
    }
}
