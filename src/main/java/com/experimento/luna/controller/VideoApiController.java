package com.experimento.luna.controller;

import com.experimento.luna.dto.VideoConfigDTO;
import com.experimento.luna.service.VideoGenerationService;
import com.experimento.luna.service.VideoProgressService;
import jakarta.servlet.http.HttpSession;
import org.springframework.core.io.FileSystemResource;
import org.springframework.core.io.Resource;
import org.springframework.http.HttpHeaders;
import org.springframework.http.HttpStatus;
import org.springframework.http.MediaType;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.*;
import org.springframework.web.multipart.MultipartFile;

import java.io.File;
import java.nio.file.Paths;
import java.util.Arrays;
import java.util.List;
import java.util.Map;

@RestController
@RequestMapping("/api")
public class VideoApiController {

    private final VideoGenerationService videoGenerationService;
    private final VideoProgressService progressService;

    public VideoApiController(VideoGenerationService videoGenerationService,
                              VideoProgressService progressService) {
        this.videoGenerationService = videoGenerationService;
        this.progressService = progressService;
    }

    @PostMapping("/generate")
    public ResponseEntity<Map<String, Object>> generate(
            @RequestParam("images") MultipartFile[] images,
            @RequestParam("durationPerPhoto") int durationPerPhoto,
            @RequestParam("fps") int fps,
            @RequestParam("resolution") String resolution,
            @RequestParam("movementType") String movementType,
            @RequestParam("movementSpeed") double movementSpeed,
            @RequestParam("transitionType") String transitionType,
            @RequestParam("transitionDuration") double transitionDuration,
            @RequestParam(value = "instructions", required = false) String instructions,
            @RequestParam(value = "audio", required = false) MultipartFile audio,
            @RequestParam(value = "subtitleText", required = false) List<String> subtitleTexts,
            HttpSession session) {

        String sessionId = session.getId();

        if (images == null || images.length == 0) {
            return ResponseEntity.badRequest().body(Map.of(
                    "success", false,
                    "error", "Debe subir al menos una imagen"
            ));
        }

        VideoConfigDTO config = new VideoConfigDTO();
        config.setDurationPerPhoto(durationPerPhoto);
        config.setFps(fps);
        config.setResolution(resolution);
        config.setMovementType(movementType);
        config.setMovementSpeed(movementSpeed);
        config.setTransitionType(transitionType);
        config.setTransitionDuration(transitionDuration);
        config.setInstructions(instructions != null ? instructions : "");

        progressService.reset(sessionId);

        List<MultipartFile> imageList = Arrays.asList(images);
        try {
            // Copiar imágenes a disco de forma síncrona UNICAMENTE por petición.
            // El procesamiento es asíncrono y los temporales multipart se borran al
            // terminar la petición, así que hay que perseguir los bytes antes.
            List<File> storedImages = videoGenerationService.storeUploadedImages(imageList, sessionId);

            File storedAudio = null;
            if (audio != null && !audio.isEmpty()) {
                storedAudio = videoGenerationService.storeUploadedAudio(audio, sessionId);
            }

            videoGenerationService.startGeneration(storedImages, config, sessionId, storedAudio, subtitleTexts);
            return ResponseEntity.ok(Map.of(
                    "success", true,
                    "message", "Generación de video iniciada",
                    "sessionId", sessionId
            ));
        } catch (Exception e) {
            return ResponseEntity.status(HttpStatus.INTERNAL_SERVER_ERROR).body(Map.of(
                    "success", false,
                    "error", e.getMessage() != null ? e.getMessage() : "Error desconocido"
            ));
        }
    }

    @GetMapping("/progress")
    public ResponseEntity<Map<String, Object>> progress(HttpSession session) {
        String sessionId = session.getId();
        VideoProgressService.ProgressInfo info = progressService.getProgress(sessionId);
        return ResponseEntity.ok(Map.of(
                "success", true,
                "progress", info.getProgress(),
                "status", info.getStatus() != null ? info.getStatus() : "Esperando...",
                "completed", info.isCompleted(),
                "failed", info.isFailed(),
                "error", info.getErrorMessage() != null ? info.getErrorMessage() : "",
                "videoFilename", info.getVideoFilename() != null ? info.getVideoFilename() : ""
        ));
    }

    @GetMapping("/download/{filename}")
    public ResponseEntity<Resource> download(@PathVariable String filename) {
        if (filename.contains("..") || filename.contains("/") || filename.contains("\\")) {
            return ResponseEntity.badRequest().build();
        }

        File file = Paths.get(videoGenerationService.getUploadDir(), filename).toFile();
        if (!file.exists()) {
            return ResponseEntity.notFound().build();
        }

        Resource resource = new FileSystemResource(file);
        return ResponseEntity.ok()
                .header(HttpHeaders.CONTENT_DISPOSITION, "attachment; filename=\"" + file.getName() + "\"")
                .contentType(MediaType.parseMediaType("video/mp4"))
                .contentLength(file.length())
                .body(resource);
    }

    @PostMapping("/cleanup")
    public ResponseEntity<Map<String, Object>> cleanup(HttpSession session) {
        String sessionId = session.getId();
        VideoProgressService.ProgressInfo info = progressService.getProgress(sessionId);

        if (info.getVideoFilename() != null && !info.getVideoFilename().isEmpty()) {
            videoGenerationService.deleteVideoFile(info.getVideoFilename());
        }
        progressService.reset(sessionId);

        return ResponseEntity.ok(Map.of(
                "success", true,
                "message", "Limpieza completada"
        ));
    }
}