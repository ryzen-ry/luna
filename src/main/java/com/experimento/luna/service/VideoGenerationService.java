package com.experimento.luna.service;

import com.experimento.luna.dto.VideoConfigDTO;
import com.experimento.luna.ai.AIMovementAdvisor;
import com.experimento.luna.ai.PromptDirectives;
import com.experimento.luna.ai.PromptEngine;
import com.experimento.luna.model.MovementType;
import com.experimento.luna.model.TransitionType;
import org.bytedeco.javacv.FFmpegFrameGrabber;
import org.bytedeco.javacv.FFmpegFrameRecorder;
import org.bytedeco.javacv.Frame;
import org.bytedeco.javacv.OpenCVFrameConverter;
import org.bytedeco.javacpp.DoublePointer;
import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.MatVector;
import org.bytedeco.opencv.opencv_core.Size;
import org.bytedeco.opencv.opencv_imgproc.CLAHE;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;

import java.awt.Color;
import java.awt.Font;
import java.awt.FontMetrics;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.nio.Buffer;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.FloatBuffer;
import java.nio.ShortBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.UUID;

import static org.bytedeco.opencv.global.opencv_core.addWeighted;
import static org.bytedeco.opencv.global.opencv_imgcodecs.imdecode;
import static org.bytedeco.opencv.global.opencv_imgproc.COLOR_BGR2RGB;
import static org.bytedeco.opencv.global.opencv_imgproc.INTER_CUBIC;
import static org.bytedeco.opencv.global.opencv_core.BORDER_CONSTANT;
import static org.bytedeco.opencv.global.opencv_imgproc.cvtColor;
import static org.bytedeco.opencv.global.opencv_imgproc.resize;
import static org.bytedeco.opencv.global.opencv_imgproc.warpAffine;
import static org.bytedeco.opencv.global.opencv_imgproc.createCLAHE;

@Service
public class VideoGenerationService {

    private static final Logger log = LoggerFactory.getLogger(VideoGenerationService.class);
    private static final OpenCVFrameConverter.ToMat FRAME_CONVERTER = new OpenCVFrameConverter.ToMat();

    private final VideoProgressService progressService;
    private final AIMovementAdvisor movementAdvisor;
    private final PromptEngine promptEngine;
    private final String uploadDir;
    // Pool propio de generación. Usamos nuestro propio hilo en vez de depender de la
    // proxy de @Async de Spring, que en algunos entornos no llega a ejecutar la tarea
    // y dejaba el video "colgado" en 0% sin avance ni error.
    private final java.util.concurrent.ExecutorService videoExecutor;

    public VideoGenerationService(VideoProgressService progressService,
                                  AIMovementAdvisor movementAdvisor,
                                  PromptEngine promptEngine,
                                  org.springframework.core.env.Environment env) {
        this.progressService = progressService;
        this.movementAdvisor = movementAdvisor;
        this.promptEngine = promptEngine;
        this.uploadDir = env.getProperty("luna.video.upload-dir",
                System.getProperty("java.io.tmpdir") + "/luna-videos");
        this.videoExecutor = java.util.concurrent.Executors.newFixedThreadPool(2);
    }

    @jakarta.annotation.PreDestroy
    public void shutdown() {
        videoExecutor.shutdownNow();
    }

    /**
     * Lanza la generación del video de forma asíncrona en el pool interno del servicio.
     * Devuelve de inmediato; el progreso se consulta vía /api/progress.
     */
    public void startGeneration(List<File> images, VideoConfigDTO config, String sessionId,
                                File audioFile, List<String> subtitleTexts) {
        videoExecutor.submit(() -> {
            try {
                generateVideo(images, config, sessionId, audioFile, subtitleTexts);
            } catch (Throwable t) {
                // Nunca dejar la sesión "colgada": cualquier error se refleja en el progreso.
                log.error("Error fatal iniciando generación de video", t);
                progressService.markFailed(sessionId,
                        t.getMessage() != null ? t.getMessage() : t.getClass().getSimpleName());
            }
        });
    }

    /**
     * Copia las imágenes subidas a un directorio persistente de forma síncrona.
     * Necesario porque los archivos temporales del multipart se borran al terminar la
     * petición HTTP, antes de que el hilo asíncrono pueda leerlos.
     */
    public List<File> storeUploadedImages(List<MultipartFile> images, String sessionId) throws Exception {
        List<MultipartFile> valid = validateImages(images);
        if (valid.isEmpty()) {
            throw new IllegalArgumentException("No se proporcionaron imágenes válidas");
        }
        Path stagingDir = Paths.get(uploadDir, "staging", sessionId);
        Files.createDirectories(stagingDir);
        List<File> stored = new ArrayList<>();
        for (MultipartFile file : valid) {
            String name = "img_" + UUID.randomUUID().toString().substring(0, 8) + "_"
                    + sanitizeFilename(file.getOriginalFilename());
            Path dest = stagingDir.resolve(name);
            file.transferTo(dest);
            stored.add(dest.toFile());
        }
        return stored;
    }

    /**
     * Guarda un archivo de audio subido en el directorio de staging de la sesión.
     */
    public File storeUploadedAudio(MultipartFile audio, String sessionId) throws Exception {
        if (audio == null || audio.isEmpty() || !isValidAudio(audio)) {
            throw new IllegalArgumentException("El archivo de audio no es válido");
        }
        Path stagingDir = Paths.get(uploadDir, "staging", sessionId);
        Files.createDirectories(stagingDir);
        String name = "audio_" + UUID.randomUUID().toString().substring(0, 8) + "_"
                + sanitizeFilename(audio.getOriginalFilename());
        Path dest = stagingDir.resolve(name);
        audio.transferTo(dest);
        return dest.toFile();
    }

    private boolean isValidAudio(MultipartFile audio) {
        String contentType = audio.getContentType() != null ? audio.getContentType() : "";
        String filename = audio.getOriginalFilename() != null ? audio.getOriginalFilename().toLowerCase() : "";
        return contentType.startsWith("audio/")
                || contentType.equals("video/mp4")
                || filename.endsWith(".mp3") || filename.endsWith(".wav")
                || filename.endsWith(".m4a") || filename.endsWith(".aac")
                || filename.endsWith(".ogg") || filename.endsWith(".flac")
                || filename.endsWith(".wma") || filename.endsWith(".mp4");
    }

    private String sanitizeFilename(String name) {
        if (name == null || name.isBlank()) {
            return "foto.jpg";
        }
        return name.replaceAll("[^a-zA-Z0-9._-]", "_");
    }

    /**
     * Genera un video con efecto Ken Burns a partir de una lista de imágenes.
     */
    public String generateVideo(List<File> images,
                                VideoConfigDTO config,
                                String sessionId,
                                File audioFile,
                                List<String> subtitleTexts) throws Exception {
        try {
            // 1. Validar imágenes
            if (images == null || images.isEmpty()) {
                throw new IllegalArgumentException("No se proporcionaron imágenes válidas");
            }

            // 2. Configurar parámetros del video
            int[] resolution = parseResolution(config.getResolution());
            int outputWidth = resolution[0];
            int outputHeight = resolution[1];
            int fps = config.getFps();
            double transitionDurationMs = config.getTransitionDuration() * 1000;

            // Preparar directorio de salida
            Files.createDirectories(Paths.get(uploadDir));
            String videoFilename = "luna_" + UUID.randomUUID().toString().substring(0, 8) + ".mp4";
            String videoPath = Paths.get(uploadDir, videoFilename).toString();

            progressService.update(sessionId, 2, "Subiendo imágenes y preparando entorno...");

            // 3. Cargar todas las imágenes como Mats y aplicar las directivas del prompt
            List<Mat> baseMats = loadPhotos(images);
            PromptDirectives directives = promptEngine.parse(config.getInstructions());

            // Aplicar fusiones: "une la imagen A con la imagen B" -> una sola imagen combinada
            boolean[] skip = new boolean[baseMats.size()];
            if (!directives.merges.isEmpty()) {
                for (PromptDirectives.MergeDirective md : directives.merges) {
                    if (md.a < 0 || md.b < 0 || md.a >= baseMats.size() || md.b >= baseMats.size()
                            || md.a == md.b || skip[md.a] || skip[md.b]) {
                        continue;
                    }
                    Mat blended = blendImages(baseMats.get(md.a), baseMats.get(md.b), md.opacity);
                    baseMats.get(md.a).release();
                    baseMats.set(md.a, blended);
                    skip[md.b] = true;
                    log.info("Fusión aplicada: imagen {} + imagen {} -> imagen {}", md.a + 1, md.b + 1, md.a + 1);
                }
            }

            // Construir la lista final de fotos y el mapeo a los índices originales
            List<Mat> photoMats = new ArrayList<>();
            List<Integer> originalIndex = new ArrayList<>();
            for (int i = 0; i < baseMats.size(); i++) {
                if (!skip[i]) {
                    photoMats.add(baseMats.get(i));
                    originalIndex.add(i);
                } else {
                    baseMats.get(i).release();
                }
            }
            progressService.update(sessionId, 8, "Imágenes cargadas. Iniciando codificación...");

            // Mapar el texto de subtítulo de cada foto (según el subido original)
            String[] photoSubtitleTexts = new String[photoMats.size()];
            for (int p = 0; p < photoMats.size(); p++) {
                int orig = originalIndex.get(p);
                String txt = (subtitleTexts != null && orig < subtitleTexts.size())
                        ? subtitleTexts.get(orig) : null;
                photoSubtitleTexts[p] = (txt != null) ? txt.trim() : null;
            }

            // Movimiento base (puede venir del prompt o de la configuración)
            MovementType configuredMovement = MovementType.fromString(config.getMovementType());
            MovementType baseMovement = directives.globalMovement != null
                    ? directives.globalMovement : configuredMovement;

            // Duración por foto (ms) según directivas del prompt
            int defaultDurationMs = config.getDurationPerPhoto() * 1000;
            int[] originalDurationMs = new int[baseMats.size()];
            java.util.Arrays.fill(originalDurationMs, defaultDurationMs);
            if (!directives.photos.isEmpty()) {
                for (java.util.Map.Entry<Integer, PromptDirectives.PhotoDirective> e : directives.photos.entrySet()) {
                    int idx = e.getKey();
                    PromptDirectives.PhotoDirective pd = e.getValue();
                    if (idx >= 0 && idx < originalDurationMs.length && pd.hasDuration) {
                        originalDurationMs[idx] = (int) Math.round(pd.duration * 1000.0);
                    }
                }
            }
            int[] durationPerPhotoMsArray = new int[photoMats.size()];
            for (int p = 0; p < photoMats.size(); p++) {
                durationPerPhotoMsArray[p] = originalDurationMs[originalIndex.get(p)];
            }

            // Movimiento por foto (el prompt puede anular; RANDOM usa la red neuronal)
            List<MovementType> movementsPerPhoto = new ArrayList<>();
            for (int p = 0; p < photoMats.size(); p++) {
                int orig = originalIndex.get(p);
                PromptDirectives.PhotoDirective pd = directives.photos.get(orig);
                MovementType mv;
                if (pd != null && pd.hasMovement) {
                    mv = pd.movement == MovementType.RANDOM ? movementAdvisor.advise(photoMats.get(p)) : pd.movement;
                } else if (baseMovement == MovementType.RANDOM) {
                    mv = movementAdvisor.advise(photoMats.get(p));
                } else {
                    mv = baseMovement;
                }
                movementsPerPhoto.add(mv);
            }

            // Transición base (el prompt puede anular el tipo global o por par)
            TransitionType configuredTransition = TransitionType.fromString(config.getTransitionType());
            TransitionType transitionType = directives.globalTransition != null
                    ? directives.globalTransition : configuredTransition;

            TransitionType[] effectiveTransitions = new TransitionType[photoMats.size()];
            boolean[] hasTransition = new boolean[photoMats.size()];
            for (int i = 0; i < photoMats.size(); i++) {
                PromptDirectives.TransitionDirective td = directives.transitions.get(originalIndex.get(i));
                effectiveTransitions[i] = td != null ? td.type : transitionType;
                if (i < photoMats.size() - 1) {
                    hasTransition[i] = effectiveTransitions[i] != TransitionType.NONE;
                }
            }

            // Si hay audio, la duración total del video se ajusta a la del audio.
            AudioData audioData = null;
            long[] audioCursor = {0L};
            if (audioFile != null && audioFile.exists()) {
                progressService.update(sessionId, 9, "Leyendo archivo de audio...");
                audioData = readAudio(audioFile);
                durationPerPhotoMsArray = computeDurationsFromAudio(audioData, photoMats.size(),
                        hasTransition, transitionDurationMs);
                log.info("Audio cargado: {} canales, {} Hz, duración {} s",
                        audioData.channels, audioData.sampleRate, audioData.durationSeconds());
            }

            FFmpegFrameRecorder recorder = createRecorder(videoPath, outputWidth, outputHeight, fps, audioData);
            // Barras de subtítulo pre-renderizadas por foto.
            Mat[] subtitleBars = new Mat[photoMats.size()];
            for (int p = 0; p < photoMats.size(); p++) {
                subtitleBars[p] = (photoSubtitleTexts[p] != null && !photoSubtitleTexts[p].isEmpty())
                        ? renderSubtitleBar(photoSubtitleTexts[p], outputWidth, outputHeight)
                        : null;
            }
            try {
                recorder.start();
                log.info("Recorder iniciado para: {}", videoPath);

                // Calcular fotogramas totales
                long totalFrames = calculateTotalFrames(photoMats.size(), durationPerPhotoMsArray,
                        transitionDurationMs, hasTransition, fps);
                long frameCounter = 0;

                // 4. Procesar cada imagen
                for (int photoIndex = 0; photoIndex < photoMats.size(); photoIndex++) {
                    Mat currentPhoto = photoMats.get(photoIndex);
                    int framesForPhoto = (int) Math.round(durationPerPhotoMsArray[photoIndex] / 1000.0 * fps);

                    // Mejorar imagen (ajuste de contraste ligero)
                    Mat enhancedPhoto = enhancePhoto(currentPhoto);
                    MovementType movement = movementsPerPhoto.get(photoIndex);

                    progressService.update(sessionId,
                            (int) (8 + (photoIndex * 100.0 / photoMats.size()) * 0.7),
                            "Procesando foto " + (photoIndex + 1) + " de " + photoMats.size());

                    // Generar fotogramas para esta foto (durante su duración completa)
                    int framesIncludingTransition = framesForPhoto;
                    if (hasTransition[photoIndex]) {
                        framesIncludingTransition += (int) Math.round(transitionDurationMs / 1000.0 * fps);
                    }

                    for (int frameIdx = 0; frameIdx < framesIncludingTransition; frameIdx++) {
                        // Calcular el rectángulo Ken Burns para este fotograma
                        double progress01 = framesIncludingTransition > 1
                                ? (double) frameIdx / (framesIncludingTransition - 1)
                                : 0.0;

                        // Congelar la imagen saliente durante la zona de transición:
                        // evita el doble movimiento (saliente + entrante) que se ve
                        // como temblor/vibración.
                        double freezeAt = framesIncludingTransition > 1
                                ? (double) framesForPhoto / (framesIncludingTransition - 1)
                                : 1.0;
                        double currentProgress = Math.min(progress01, freezeAt);

                        Mat kenBurnsFrame = applyKenBurns(enhancedPhoto, movement,
                                config.getMovementSpeed(), currentProgress, outputWidth, outputHeight);

                        Mat outputFrame;

                        // Aplicar transición si no es la última foto y estamos en la zona de transición
                        if (hasTransition[photoIndex]) {
                            int transitionFrames = (int) Math.round(transitionDurationMs / 1000.0 * fps);
                            int transitionStartFrame = framesForPhoto;

                            if (frameIdx >= transitionStartFrame) {
                                // Estamos en la zona de transición
                                double t = transitionFrames > 0
                                        ? (double) (frameIdx - transitionStartFrame) / transitionFrames
                                        : 0.0;
                                t = Math.min(1.0, Math.max(0.0, t));

                                Mat nextPhoto = photoMats.get(photoIndex + 1);
                                Mat enhancedNext = enhancePhoto(nextPhoto);
                                MovementType nextMovement = movementsPerPhoto.get(photoIndex + 1);

                                Mat nextKenBurns = applyKenBurns(enhancedNext, nextMovement,
                                        config.getMovementSpeed(), t, outputWidth, outputHeight);

                                outputFrame = applyTransition(kenBurnsFrame, nextKenBurns, t,
                                        effectiveTransitions[photoIndex]);
                                nextKenBurns.release();
                                enhancedNext.release();
                            } else {
                                outputFrame = kenBurnsFrame;
                            }
                        } else {
                            outputFrame = kenBurnsFrame;
                        }

                        // Mostrar el subtítulo de la foto actual dentro de su segmento
                        if (subtitleBars[photoIndex] != null) {
                            long fadeInFrames = Math.max(1, Math.round(fps * 0.25));
                            double fade = Math.min(1.0, frameIdx / (double) fadeInFrames);
                            overlaySubtitle(outputFrame, subtitleBars[photoIndex], 0.65 * fade);
                        }

                        // Escribir pista de audio sincronizada con el fotograma actual
                        if (audioData != null) {
                            recordAudioForFrame(recorder, audioData, frameCounter, totalFrames, audioCursor);
                        }

                        // Escribir fotograma
                        org.bytedeco.javacv.Frame frame = FRAME_CONVERTER.convert(outputFrame);
                        recorder.record(frame);

                        if (outputFrame != kenBurnsFrame) {
                            kenBurnsFrame.release();
                        }
                        outputFrame.release();

                        frameCounter++;
                        // Actualizar progreso: 8% - 95%
                        int progress = 8 + (int) ((frameCounter * 100.0 / totalFrames) * 0.87);
                        progressService.update(sessionId, progress,
                                "Generando fotograma " + frameCounter + " de " + totalFrames);
                    }

                    enhancedPhoto.release();
                }

                // 5. Finalizar codificación: escribir el audio restante
                if (audioData != null) {
                    flushRemainingAudio(recorder, audioData, totalFrames, audioCursor);
                }
                progressService.update(sessionId, 97, "Codificando video final...");
                recorder.stop();
                recorder.release();
                log.info("Video generado: {}", videoPath);
            } finally {
                // Liberar las barras de subtítulos pre-renderizadas
                for (Mat bar : subtitleBars) {
                    if (bar != null) {
                        bar.release();
                    }
                }
            }

            // 6. Liberar memoria de las fotos
            for (Mat mat : photoMats) {
                mat.release();
            }
            cleanupStaging(images);
            if (audioFile != null) {
                try {
                    Files.deleteIfExists(audioFile.toPath());
                } catch (Exception e) {
                    log.warn("No se pudo eliminar audio de staging: {}", audioFile, e);
                }
            }

            progressService.markCompleted(sessionId, videoFilename);
            return videoFilename;

        } catch (Throwable e) {
            log.error("Error generando video", e);
            progressService.markFailed(sessionId, e.getMessage() != null ? e.getMessage() : "Error desconocido");
            return null;
        }
    }

    /**
     * Crea el FFmpegFrameRecorder configurado con H.264.
     */
    private FFmpegFrameRecorder createRecorder(String path, int width, int height, int fps, AudioData audioData) {
        FFmpegFrameRecorder recorder = new FFmpegFrameRecorder(path, width, height);
        recorder.setVideoCodec(org.bytedeco.ffmpeg.global.avcodec.AV_CODEC_ID_H264);
        recorder.setFormat("mp4");
        recorder.setFrameRate(fps);
        // NO usar setVideoQuality(): en libx264 el valor calidad 0 == CRF 0 == LOSSless,
        // que dispara el uso de memoria y CPU del encoder hasta agotar la RAM (avcodec -12).
        // Aquí se usa un modo por BITRATE fijo, mucho más ligero en memoria.
        recorder.setVideoBitrate(6_000_000); // 6 Mbps, buena calidad y bajo consumo de memoria
        recorder.setPixelFormat(org.bytedeco.ffmpeg.global.avutil.AV_PIX_FMT_YUV420P);
        if (audioData != null) {
            recorder.setAudioCodec(org.bytedeco.ffmpeg.global.avcodec.AV_CODEC_ID_AAC);
            recorder.setSampleRate(audioData.sampleRate);
            recorder.setAudioChannels(audioData.channels);
            recorder.setAudioBitrate(128_000); // 128 kbps AAC
        }
        return recorder;
    }

    /**
     * Valida que las imágenes sean de extensiones permitidas.
     */
    private List<MultipartFile> validateImages(List<MultipartFile> images) {
        List<MultipartFile> valid = new ArrayList<>();
        if (images == null) {
            return valid;
        }
        for (MultipartFile file : images) {
            if (file == null || file.isEmpty()) {
                continue;
            }
            String contentType = file.getContentType() != null ? file.getContentType() : "";
            String filename = file.getOriginalFilename() != null ? file.getOriginalFilename().toLowerCase() : "";
            boolean validType = contentType.startsWith("image/")
                    || filename.endsWith(".jpg") || filename.endsWith(".jpeg")
                    || filename.endsWith(".png") || filename.endsWith(".bmp")
                    || filename.endsWith(".webp");
            if (validType) {
                valid.add(file);
            }
        }
        return valid;
    }

    /**
     * Carga los bytes de cada imagen como Mat de OpenCV.
     */
    private List<Mat> loadPhotos(List<File> images) throws Exception {
        List<Mat> mats = new ArrayList<>();
        for (File file : images) {
            byte[] bytes = Files.readAllBytes(file.toPath());
            // Crear un Mat de 1 fila con los bytes de la imagen
            Mat buf = new Mat(1, bytes.length, org.bytedeco.opencv.global.opencv_core.CV_8UC1);
            buf.data().put(bytes);
            Mat mat = imdecode(buf, org.bytedeco.opencv.global.opencv_imgcodecs.IMREAD_COLOR);
            buf.release();
            if (mat != null && !mat.empty()) {
                mats.add(mat);
            }
        }
        return mats;
    }

    /**
     * Aplica una mejora ligera de contraste a la imagen.
     */
    private Mat enhancePhoto(Mat photo) {
        Mat lab = new Mat();
        cvtColor(photo, lab, org.bytedeco.opencv.global.opencv_imgproc.COLOR_BGR2Lab);
        MatVector channels = new MatVector();
        org.bytedeco.opencv.global.opencv_core.split(lab, channels);
        CLAHE clahe = createCLAHE();
        clahe.setClipLimit(2.0);
        clahe.setTilesGridSize(new Size(8, 8));
        Mat enhancedL = new Mat();
        clahe.apply(channels.get(0), enhancedL);
        channels.put(0, enhancedL);
        Mat result = new Mat();
        org.bytedeco.opencv.global.opencv_core.merge(channels, result);
        cvtColor(result, result, org.bytedeco.opencv.global.opencv_imgproc.COLOR_Lab2BGR);
        for (long i = 0; i < channels.size(); i++) {
            channels.get(i).release();
        }
        enhancedL.release();
        lab.release();
        return result;
    }

    /**
     * Aplica el efecto Ken Burns a una imagen para un fotograma dado.
     * Usa coordenadas de sub-píxel y warpAffine para un movimiento completamente
     * fluido (sin saltos entre fotogramas que causan el efecto de vibración).
     */
    private Mat applyKenBurns(Mat source, MovementType movement, double speed,
                              double progress, int outWidth, int outHeight) {
        double srcW = source.cols();
        double srcH = source.rows();

        // Proporción de aspecto del video de salida
        double targetAspect = (double) outWidth / outHeight;
        double sourceAspect = srcW / srcH;

        // El área base de recorte cubre toda la imagen (cover)
        double baseW, baseH, baseX, baseY;
        if (sourceAspect > targetAspect) {
            // La imagen es más ancha - recortar los lados
            baseH = srcH;
            baseW = srcH * targetAspect;
            baseX = (srcW - baseW) / 2.0;
            baseY = 0;
        } else {
            // La imagen es más alta - recortar arriba/abajo
            baseW = srcW;
            baseH = srcW / targetAspect;
            baseX = 0;
            baseY = (srcH - baseH) / 2.0;
        }

        // Rango de zoom: 1.0 a 1.25 (hasta 25% de zoom) según la velocidad
        double zoomRange = 0.25 * speed;
        zoomRange = Math.min(0.6, Math.max(0.0, zoomRange));

        double cropW, cropH, cropX, cropY;

        switch (movement) {
            case ZOOM_IN: {
                double zoom = 1.0 + zoomRange * progress;
                cropW = baseW / zoom;
                cropH = baseH / zoom;
                cropX = baseX + (baseW - cropW) / 2.0;
                cropY = baseY + (baseH - cropH) / 2.0;
                break;
            }
            case ZOOM_OUT: {
                double zoom = 1.0 + zoomRange * (1.0 - progress);
                cropW = baseW / zoom;
                cropH = baseH / zoom;
                cropX = baseX + (baseW - cropW) / 2.0;
                cropY = baseY + (baseH - cropH) / 2.0;
                break;
            }
            case PAN_LEFT: {
                double zoom = 1.0 + zoomRange * 0.5;
                cropW = baseW / zoom;
                cropH = baseH / zoom;
                double maxOffset = baseW - cropW;
                cropX = baseX + maxOffset * (1.0 - progress);
                cropY = baseY + (baseH - cropH) / 2.0;
                break;
            }
            case PAN_RIGHT: {
                double zoom = 1.0 + zoomRange * 0.5;
                cropW = baseW / zoom;
                cropH = baseH / zoom;
                double maxOffset = baseW - cropW;
                cropX = baseX + maxOffset * progress;
                cropY = baseY + (baseH - cropH) / 2.0;
                break;
            }
            case PAN_UP: {
                double zoom = 1.0 + zoomRange * 0.5;
                cropW = baseW / zoom;
                cropH = baseH / zoom;
                cropX = baseX + (baseW - cropW) / 2.0;
                double maxOffset = baseH - cropH;
                cropY = baseY + maxOffset * (1.0 - progress);
                break;
            }
            case PAN_DOWN: {
                double zoom = 1.0 + zoomRange * 0.5;
                cropW = baseW / zoom;
                cropH = baseH / zoom;
                cropX = baseX + (baseW - cropW) / 2.0;
                double maxOffset = baseH - cropH;
                cropY = baseY + maxOffset * progress;
                break;
            }
            default: {
                double zoom = 1.0 + zoomRange * progress;
                cropW = baseW / zoom;
                cropH = baseH / zoom;
                cropX = baseX + (baseW - cropW) / 2.0;
                cropY = baseY + (baseH - cropH) / 2.0;
                break;
            }
        }

        // Asegurar que el rectángulo está dentro de los límites
        cropW = Math.max(8, cropW);
        cropH = Math.max(8, cropH);
        cropX = Math.max(0, Math.min(cropX, srcW - cropW));
        cropY = Math.max(0, Math.min(cropY, srcH - cropH));

        // Matriz afín de sub-píxel: mapea el rectángulo origen al tamaño de salida
        double scaleX = outWidth / cropW;
        double scaleY = outHeight / cropH;

        DoublePointer mData = new DoublePointer(6);
        mData.put(0, scaleX);
        mData.put(1, 0);
        mData.put(2, -cropX * scaleX);
        mData.put(3, 0);
        mData.put(4, scaleY);
        mData.put(5, -cropY * scaleY);
        Mat affine = new Mat(2, 3, org.bytedeco.opencv.global.opencv_core.CV_64FC1, mData);

        // Usamos la sobrecarga básica warpAffine(Mat, Mat, Mat, Size) que existe en todas las
        // versiones de OpenCV/JavaCV (incluso con Resolver/Caching de dependencias distintas en
        // distintos entornos de build). Por defecto usa INTER_LINEAR + BORDER_CONSTANT, lo que
        // resulta en una interpolación de alta calidad para el efecto Ken Burns.
        Mat output = new Mat();
        warpAffine(source, output, affine, new Size(outWidth, outHeight));

        affine.release();
        return output;
    }

    /**
     * Aplica una transición entre dos fotogramas.
     */
    private Mat applyTransition(Mat fromFrame, Mat toFrame, double t, TransitionType transition) {
        int width = fromFrame.cols();
        int height = fromFrame.rows();
        Mat result = new Mat();

        switch (transition) {
            case FADE: {
                addWeighted(fromFrame, 1.0 - t, toFrame, t, 0.0, result);
                break;
            }
            case SLIDE_LEFT: {
                int offset = (int) (t * width);
                result = new Mat(height, width, fromFrame.type());
                Mat leftPart = result.colRange(0, offset);
                Mat rightPart = result.colRange(offset, width);
                Mat toLeftPart = toFrame.colRange(width - offset, width);
                Mat fromRightPart = fromFrame.colRange(offset, width);
                toLeftPart.copyTo(leftPart);
                fromRightPart.copyTo(rightPart);
                leftPart.release();
                rightPart.release();
                toLeftPart.release();
                fromRightPart.release();
                break;
            }
            case SLIDE_RIGHT: {
                int offset = (int) (t * width);
                result = new Mat(height, width, fromFrame.type());
                Mat leftPart = result.colRange(0, width - offset);
                Mat rightPart = result.colRange(width - offset, width);
                Mat toRightPart = toFrame.colRange(0, offset);
                Mat fromLeftPart = fromFrame.colRange(0, width - offset);
                fromLeftPart.copyTo(leftPart);
                toRightPart.copyTo(rightPart);
                leftPart.release();
                rightPart.release();
                toRightPart.release();
                fromLeftPart.release();
                break;
            }
            case SLIDE_UP: {
                int offset = (int) (t * height);
                result = new Mat(height, width, fromFrame.type());
                Mat topPart = result.rowRange(0, offset);
                Mat bottomPart = result.rowRange(offset, height);
                Mat toTopPart = toFrame.rowRange(height - offset, height);
                Mat fromBottomPart = fromFrame.rowRange(offset, height);
                toTopPart.copyTo(topPart);
                fromBottomPart.copyTo(bottomPart);
                topPart.release();
                bottomPart.release();
                toTopPart.release();
                fromBottomPart.release();
                break;
            }
            case SLIDE_DOWN: {
                int offset = (int) (t * height);
                result = new Mat(height, width, fromFrame.type());
                Mat topPart = result.rowRange(0, height - offset);
                Mat bottomPart = result.rowRange(height - offset, height);
                Mat toBottomPart = toFrame.rowRange(0, offset);
                Mat fromTopPart = fromFrame.rowRange(0, height - offset);
                fromTopPart.copyTo(topPart);
                toBottomPart.copyTo(bottomPart);
                topPart.release();
                bottomPart.release();
                toBottomPart.release();
                fromTopPart.release();
                break;
            }
            case NONE:
            default: {
                addWeighted(fromFrame, 1.0 - t, toFrame, t, 0.0, result);
                break;
            }
        }
        return result;
    }

    /**
     * Convierte un Mat BGR a un Frame RGB para el recorder.
     */
    private org.bytedeco.javacv.Frame convertMatToFrame(Mat bgrMat) {
        Mat rgb = new Mat();
        cvtColor(bgrMat, rgb, COLOR_BGR2RGB);
        return FRAME_CONVERTER.convert(rgb);
    }

    /**
     * Calcula el número total de fotogramas considerando duraciones por foto.
     */
    private long calculateTotalFrames(int numPhotos, int[] durationPerPhotoMsArray,
                                      double transitionDurationMs, boolean[] hasTransition, int fps) {
        long total = 0;
        for (int i = 0; i < numPhotos; i++) {
            int framesPerPhoto = (int) Math.round(durationPerPhotoMsArray[i] / 1000.0 * fps);
            total += framesPerPhoto;
            if (i < numPhotos - 1 && hasTransition[i]) {
                total += (int) Math.round(transitionDurationMs / 1000.0 * fps);
            }
        }
        return total;
    }

    /**
     * Combina dos imágenes en una sola (fusión al 50%).
     */
    private Mat blendImages(Mat a, Mat b, double opacity) {
        Mat resizedB = new Mat();
        resize(b, resizedB, new Size(a.cols(), a.rows()), 0, 0, INTER_CUBIC);
        Mat out = new Mat();
        double weightB = Math.min(1.0, Math.max(0.0, opacity));
        addWeighted(a, 1.0 - weightB, resizedB, weightB, 0.0, out);
        resizedB.release();
        return out;
    }

    /**
     * Parsea una resolución "1920x1080" a un arreglo {width, height}.
     */
    private int[] parseResolution(String resolution) {
        if (resolution == null || !resolution.contains("x")) {
            return new int[]{1920, 1080};
        }
        try {
            String[] parts = resolution.trim().toLowerCase().split("x");
            int width = Integer.parseInt(parts[0].trim());
            int height = Integer.parseInt(parts[1].trim());
            return new int[]{width, height};
        } catch (Exception e) {
            return new int[]{1920, 1080};
        }
    }

    /**
     * Limpia un archivo de video generado.
     */
    public void deleteVideoFile(String filename) {
        try {
            Path path = Paths.get(uploadDir, filename);
            Files.deleteIfExists(path);
        } catch (Exception e) {
            log.warn("No se pudo eliminar el video: {}", filename, e);
        }
    }

    /**
     * Elimina los archivos de staging ya procesados.
     */
    private void cleanupStaging(List<File> images) {
        for (File file : images) {
            try {
                Files.deleteIfExists(file.toPath());
            } catch (Exception e) {
                log.warn("No se pudo eliminar staging: {}", file, e);
            }
        }
    }

    /**
     * Obtiene el directorio de subida.
     */
    public String getUploadDir() {
        return uploadDir;
    }

    // =========================================================================
    //  AUDIO
    // =========================================================================

    /** Datos de PCM decodificados del archivo de audio (16-bit, interleaved). */
    private static class AudioData {
        final short[] pcm;
        final int sampleRate;
        final int channels;

        AudioData(short[] pcm, int sampleRate, int channels) {
            this.pcm = pcm;
            this.sampleRate = sampleRate > 0 ? sampleRate : 44100;
            this.channels = channels > 0 ? channels : 2;
        }

        long durationSeconds() {
            return pcm.length / (long) channels / this.sampleRate;
        }
    }

    /**
     * Lee un archivo de audio y lo decodifica todo a PCM de 16 bits interleaved.
     */
    private AudioData readAudio(File file) throws Exception {
        FFmpegFrameGrabber grabber = new FFmpegFrameGrabber(file);
        grabber.start();
        int channels = Math.max(1, grabber.getAudioChannels());
        int sampleRate = grabber.getSampleRate();
        ByteArrayOutputStream out = new ByteArrayOutputStream();
        Frame f;
        try {
            while ((f = grabber.grabSamples()) != null && f.samples != null) {
                Buffer[] buffers = f.samples;
                if (buffers.length == 0) {
                    continue;
                }
                int n = Integer.MAX_VALUE;
                for (Buffer b : buffers) {
                    n = Math.min(n, b.remaining());
                }
                if (n <= 0) {
                    continue;
                }
                if (buffers.length >= channels && buffers.length > 1) {
                    // Formato planar: cada buffer es un canal
                    for (int s = 0; s < n; s++) {
                        for (int c = 0; c < channels; c++) {
                            appendSample(out, buffers[c], s);
                        }
                    }
                } else {
                    // Formato interleaved: un solo buffer con todos los canales
                    Buffer b = buffers[0];
                    int total = Math.min(n * channels, b.remaining());
                    for (int s = 0; s < total; s++) {
                        appendSample(out, b, s);
                    }
                }
            }
        } finally {
            try {
                grabber.stop();
            } catch (Exception ignored) {
            }
            grabber.release();
        }
        byte[] bytes = out.toByteArray();
        short[] pcm = new short[bytes.length / 2];
        ByteBuffer bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        bb.asShortBuffer().get(pcm);
        return new AudioData(pcm, sampleRate, channels);
    }

    private void appendSample(ByteArrayOutputStream out, Buffer b, int index) {
        if (b instanceof ShortBuffer) {
            byte[] s = shortToBytes(((ShortBuffer) b).get(b.position() + index));
            out.write(s, 0, 2);
        } else if (b instanceof FloatBuffer) {
            float val = ((FloatBuffer) b).get(b.position() + index);
            int clipped = Math.max(-32768, Math.min(32767, Math.round(val * 32767f)));
            byte[] s = shortToBytes((short) clipped);
            out.write(s, 0, 2);
        }
    }

    private byte[] shortToBytes(short v) {
        // little endian
        return new byte[]{(byte) (v & 0xFF), (byte) ((v >> 8) & 0xFF)};
    }

    /**
     * Distribuye la duración total del audio entre las fotos, descontando las transiciones.
     */
    private int[] computeDurationsFromAudio(AudioData audioData, int numPhotos,
                                            boolean[] hasTransition, double transitionDurationMs) {
        long totalMs = audioData.pcm.length * 1000L / audioData.channels / audioData.sampleRate;
        int numTransitions = 0;
        for (int i = 0; i < numPhotos - 1; i++) {
            if (hasTransition[i]) {
                numTransitions++;
            }
        }
        long usable = totalMs - (long) (numTransitions * transitionDurationMs);
        if (usable < 1000) {
            usable = Math.max(1000, totalMs / 2);
        }
        long perPhoto = Math.max(500, usable / numPhotos);
        int[] arr = new int[numPhotos];
        Arrays.fill(arr, (int) perPhoto);
        long assigned = perPhoto * numPhotos + (long) (numTransitions * transitionDurationMs);
        long remainder = totalMs - assigned;
        arr[numPhotos - 1] = (int) Math.max(500, arr[numPhotos - 1] + remainder);
        return arr;
    }

    /**
     * Escribe los tramos de audio correspondientes al fotograma de video actual.
     * Reparte las muestras de audio de manera proporcional entre los fotogramas,
     * manteniendo el audio y el video sincronizados.
     */
    private void recordAudioForFrame(FFmpegFrameRecorder recorder, AudioData audio,
                                     long frameIndex, long totalFrames, long[] cursor) throws Exception {
        long target = (long) ((frameIndex + 1) * (long) audio.pcm.length / (double) totalFrames);
        target = Math.min(target, audio.pcm.length);
        int CHUNK = 8192;
        while (cursor[0] < target) {
            int len = (int) Math.min(target - cursor[0], CHUNK);
            // El tamaño de cada trama debe ser múltiplo del número de canales
            int align = audio.channels;
            len -= len % align;
            if (len < align) {
                break;
            }
            Frame af = new Frame();
            ShortBuffer sb = ShortBuffer.wrap(audio.pcm, (int) cursor[0], len);
            af.samples = new Buffer[]{sb};
            af.sampleRate = audio.sampleRate;
            af.audioChannels = audio.channels;
            recorder.record(af);
            cursor[0] += len;
        }
    }

    /**
     * Escribe cualquier muestra de audio que haya quedado sin enviar al recorder.
     */
    private void flushRemainingAudio(FFmpegFrameRecorder recorder, AudioData audio,
                                     long totalFrames, long[] cursor) throws Exception {
        if (audio.pcm.length <= 0) {
            return;
        }
        int align = audio.channels;
        while (cursor[0] + align <= audio.pcm.length) {
            int remaining = (int) (audio.pcm.length - cursor[0]);
            int len = Math.min(remaining - (remaining % align), 8192);
            if (len < align) {
                break;
            }
            Frame af = new Frame();
            ShortBuffer sb = ShortBuffer.wrap(audio.pcm, (int) cursor[0], len);
            af.samples = new Buffer[]{sb};
            af.sampleRate = audio.sampleRate;
            af.audioChannels = audio.channels;
            recorder.record(af);
            cursor[0] += len;
        }
    }

    // =========================================================================
    //  SUBTÍTULOS
    // =========================================================================

    /**
     * Superpone el recuadro del subtítulo (texto + fondo) sobre el fotograma.
     */
    private void overlaySubtitle(Mat frame, Mat bar, double strength) {
        if (bar.cols() > frame.cols() || bar.rows() > frame.rows()) {
            return;
        }
        int x = (frame.cols() - bar.cols()) / 2;
        int y = frame.rows() - bar.rows() - (int) (frame.rows() * 0.07);
        if (y < 0) {
            y = 0;
        }
        Mat roi = frame.rowRange(y, y + bar.rows()).colRange(x, x + bar.cols());
        addWeighted(roi, 1.0 - strength, bar, strength, 0.0, roi);
        roi.release();
    }

    /**
     * Renderiza el texto del subtítulo en una imagen BGR (fondo oscuro redondeado
     * y texto blanco) usando Java2D. Soporta acentos y emojis de fuentes del sistema.
     */
    private Mat renderSubtitleBar(String text, int videoWidth, int videoHeight) {
        int fontSize = Math.max(22, (int) (videoHeight * 0.04));
        Font font = new Font(Font.SANS_SERIF, Font.BOLD, fontSize);
        int maxWidth = (int) (videoWidth * 0.85);

        // Medir y partir en líneas
        BufferedImage measureImg = new BufferedImage(1, 1, BufferedImage.TYPE_INT_ARGB);
        Graphics2D mg = measureImg.createGraphics();
        mg.setFont(font);
        FontMetrics fm = mg.getFontMetrics();
        int padX = (int) (fontSize * 0.9);
        int padY = (int) (fontSize * 0.55);
        List<String> lines = new ArrayList<>();
        StringBuilder cur = new StringBuilder();
        for (String word : text.split("\\s+")) {
            String trial = cur.length() == 0 ? word : cur + " " + word;
            if (fm.stringWidth(trial) > maxWidth - padX * 2 && cur.length() > 0) {
                lines.add(cur.toString());
                cur = new StringBuilder(word);
            } else {
                cur = new StringBuilder(trial);
            }
        }
        if (cur.length() > 0) {
            lines.add(cur.toString());
        }
        int lineHeight = fm.getHeight();
        int bgW = 0;
        for (String l : lines) {
            bgW = Math.max(bgW, fm.stringWidth(l));
        }
        bgW += padX * 2;
        int bgH = lines.size() * lineHeight + padY * 2;
        mg.dispose();

        // Dibujar sobre una imagen ARGB
        BufferedImage img = new BufferedImage(bgW, bgH, BufferedImage.TYPE_INT_ARGB);
        Graphics2D g = img.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);
        g.setFont(font);
        g.setColor(new Color(0, 0, 0, 230));
        g.fillRoundRect(0, 0, bgW, bgH, Math.max(12, fontSize), Math.max(12, fontSize));
        g.setColor(Color.WHITE);
        int y = padY + fm.getAscent();
        for (String l : lines) {
            int x = (bgW - fm.stringWidth(l)) / 2;
            g.drawString(l, x, y);
            y += lineHeight;
        }
        g.dispose();
        return bufferedImageToBGRMat(img);
    }

    /**
     * Convierte un BufferedImage ARGB a un Mat BGR de 3 canales (ignora el alpha).
     */
    private Mat bufferedImageToBGRMat(BufferedImage img) {
        int w = img.getWidth();
        int h = img.getHeight();
        Mat mat = new Mat(h, w, org.bytedeco.opencv.global.opencv_core.CV_8UC3);
        byte[] data = new byte[w * h * 3];
        for (int yy = 0; yy < h; yy++) {
            for (int xx = 0; xx < w; xx++) {
                int rgb = img.getRGB(xx, yy);
                int idx = (yy * w + xx) * 3;
                data[idx] = (byte) (rgb & 0xFF);           // B
                data[idx + 1] = (byte) ((rgb >> 8) & 0xFF); // G
                data[idx + 2] = (byte) ((rgb >> 16) & 0xFF); // R
            }
        }
        mat.data().put(data);
        return mat;
    }
}