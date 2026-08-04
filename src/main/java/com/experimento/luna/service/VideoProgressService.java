package com.experimento.luna.service;

import org.springframework.stereotype.Service;

import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

@Service
public class VideoProgressService {

    public static class ProgressInfo {
        private volatile int progress;
        private volatile String status;
        private volatile boolean completed;
        private volatile boolean failed;
        private volatile String errorMessage;
        private volatile String videoFilename;

        public int getProgress() {
            return progress;
        }

        public void setProgress(int progress) {
            this.progress = Math.max(0, Math.min(100, progress));
        }

        public String getStatus() {
            return status;
        }

        public void setStatus(String status) {
            this.status = status;
        }

        public boolean isCompleted() {
            return completed;
        }

        public void setCompleted(boolean completed) {
            this.completed = completed;
        }

        public boolean isFailed() {
            return failed;
        }

        public void setFailed(boolean failed) {
            this.failed = failed;
        }

        public String getErrorMessage() {
            return errorMessage;
        }

        public void setErrorMessage(String errorMessage) {
            this.errorMessage = errorMessage;
        }

        public String getVideoFilename() {
            return videoFilename;
        }

        public void setVideoFilename(String videoFilename) {
            this.videoFilename = videoFilename;
        }
    }

    private final Map<String, ProgressInfo> progressMap = new ConcurrentHashMap<>();

    public ProgressInfo getProgress(String sessionId) {
        return progressMap.computeIfAbsent(sessionId, k -> new ProgressInfo());
    }

    public void update(String sessionId, int progress, String status) {
        ProgressInfo info = getProgress(sessionId);
        info.setProgress(progress);
        info.setStatus(status);
    }

    public void markCompleted(String sessionId, String videoFilename) {
        ProgressInfo info = getProgress(sessionId);
        info.setProgress(100);
        info.setStatus("Video generado exitosamente");
        info.setCompleted(true);
        info.setFailed(false);
        info.setVideoFilename(videoFilename);
    }

    public void markFailed(String sessionId, String errorMessage) {
        ProgressInfo info = getProgress(sessionId);
        info.setFailed(true);
        info.setErrorMessage(errorMessage);
        info.setStatus("Error: " + errorMessage);
    }

    public void reset(String sessionId) {
        progressMap.remove(sessionId);
    }
}