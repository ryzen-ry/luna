package com.experimento.luna.model;

public enum TransitionType {
    FADE,
    SLIDE_LEFT,
    SLIDE_RIGHT,
    SLIDE_UP,
    SLIDE_DOWN,
    NONE;

    public static TransitionType fromString(String value) {
        if (value == null || value.isBlank()) {
            return FADE;
        }
        try {
            return TransitionType.valueOf(value.trim().toUpperCase());
        } catch (IllegalArgumentException e) {
            return FADE;
        }
    }
}