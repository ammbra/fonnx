package com.example.onnx.fer.sample;

import org.junit.jupiter.api.Test;

import java.net.MalformedURLException;
import java.net.URL;

import static org.junit.jupiter.api.Assertions.*;

class SelectionControllerTest {

    @Test
    void chooseShouldAddUniqueUrlsUntilMaxLimit() throws MalformedURLException {
        var controller = new SelectionController(2);
        URL first = new URL("https://example.com/1.png");
        URL second = new URL("https://example.com/2.png");

        assertTrue(controller.choose(first));
        assertTrue(controller.choose(second));
        assertEquals(2, controller.selectedUrls().size());
        assertFalse(controller.isEmpty());
    }

    @Test
    void chooseShouldRejectDuplicateOrOverflow() throws MalformedURLException {
        var controller = new SelectionController(1);
        URL first = new URL("https://example.com/1.png");
        URL second = new URL("https://example.com/2.png");

        assertTrue(controller.choose(first));
        assertFalse(controller.choose(first));
        assertFalse(controller.choose(second));
        assertEquals(1, controller.selectedUrls().size());
    }

    @Test
    void resetShouldClearSelection() throws MalformedURLException {
        var controller = new SelectionController(2);
        controller.choose(new URL("https://example.com/1.png"));

        controller.reset();

        assertTrue(controller.isEmpty());
        assertEquals(0, controller.selectedUrls().size());
    }

    @Test
    void selectedUrlsShouldBeUnmodifiable() throws MalformedURLException {
        var controller = new SelectionController(2);
        controller.choose(new URL("https://example.com/1.png"));

        var selected = controller.selectedUrls();

        assertThrows(UnsupportedOperationException.class, () -> selected.add(new URL("https://example.com/2.png")));
    }
}
