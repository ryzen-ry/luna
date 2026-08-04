package com.experimento.luna.dto;

import jakarta.validation.constraints.Max;
import jakarta.validation.constraints.Min;
import jakarta.validation.constraints.NotNull;

public class VideoConfigDTO {

    @Min(value = 1, message = "La duración mínima es 1 segundo")
    @Max(value = 60, message = "La duración máxima es 60 segundos por foto")
    private int durationPerPhoto = 3;

    @Min(value = 1, message = "FPS inválidos")
    @Max(value = 120, message = "FPS inválidos")
    private int fps = 30;

    @NotNull(message = "La resolución es requerida")
    private String resolution = "1920x1080";

    @NotNull(message = "El tipo de movimiento es requerido")
    private String movementType = "ZOOM_IN";

    @Min(value = 0, message = "La velocidad mínima es 0.1x")
    @Max(value = 10, message = "La velocidad máxima es 10x")
    private double movementSpeed = 1.0;

    @NotNull(message = "El tipo de transición es requerido")
    private String transitionType = "FADE";

    @Min(value = 0, message = "La duración mínima de transición es 0.5s")
    @Max(value = 10, message = "La duración máxima de transición es 3s")
    private double transitionDuration = 1.0;

    private String instructions = "";

    // Getters y Setters
    public int getDurationPerPhoto() {
        return durationPerPhoto;
    }

    public void setDurationPerPhoto(int durationPerPhoto) {
        this.durationPerPhoto = durationPerPhoto;
    }

    public int getFps() {
        return fps;
    }

    public void setFps(int fps) {
        this.fps = fps;
    }

    public String getResolution() {
        return resolution;
    }

    public void setResolution(String resolution) {
        this.resolution = resolution;
    }

    public String getMovementType() {
        return movementType;
    }

    public void setMovementType(String movementType) {
        this.movementType = movementType;
    }

    public double getMovementSpeed() {
        return movementSpeed;
    }

    public void setMovementSpeed(double movementSpeed) {
        this.movementSpeed = movementSpeed;
    }

    public String getTransitionType() {
        return transitionType;
    }

    public void setTransitionType(String transitionType) {
        this.transitionType = transitionType;
    }

    public double getTransitionDuration() {
        return transitionDuration;
    }

    public void setTransitionDuration(double transitionDuration) {
        this.transitionDuration = transitionDuration;
    }

    public String getInstructions() {
        return instructions;
    }

    public void setInstructions(String instructions) {
        this.instructions = instructions;
    }
}