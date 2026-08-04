package com.experimento.luna.service;

import com.experimento.luna.dto.VideoConfigDTO;
import com.experimento.luna.ai.AIMovementAdvisor;
import com.experimento.luna.ai.PromptDirectives;
import com.experimento.luna.ai.PromptEngine;
import com.experimento.luna.model.MovementType;
import com.experimento.luna.model.TransitionType;
import org.bytedeco.javacv.FFmpegFrameRecorder;
import org.bytedeco.javacv.OpenCVFrameConverter;
import org.bytedeco.javacpp.DoublePointer;
import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.MatVector;
import org.bytedeco.opencv.opencv_core.Size;
import org.bytedeco.opencv.opencv_imgproc.CLAHE;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.scheduling.annotation.Async;
import org.springframework.stereotype.Service;
import org.springframework.web.multipart.MultipartFile;

import java.io.File;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.Paths;
import java.util.ArrayList;
import java.util.List;
import java.util.UUID;
import java.util.concurrent.CompletableFuture;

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

    public VideoGenerationService(VideoProgressService progressService,
                                  AIMovementAdvisor movementAdvisor,
                                  PromptEngine promptEngine,
                                  org.springframework.core.env.Environment env) {
        this.progressService = progressService;
        this.movementAdvisor = movementAdvisor;
        this.promptEngine = promptEngine;
        this.uploadDir = env.getProperty("luna.video.upload-dir",
                System.getProperty("java.io.tmpdir") + "/luna-videos");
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

    private String sanitizeFilename(String name) {
        if (name == null || name.isBlank()) {
            return "foto.jpg";
        }
        return name.replaceAll("[^a-zA-Z0-9._-]", "_");
    }

    /**
     * Genera un video con efecto Ken Burns a partir de una lista de imágenes.
     */
    @Async
    public CompletableFuture<String> generateVideo(List<File> images,
                                                   VideoConfigDTO config,
                                                   String sessionId) throws Exception {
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

            try (FFmpegFrameRecorder recorder = createRecorder(videoPath, outputWidth, outputHeight, fps)) {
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

                        // Escribir fotograma
                        org.bytedeco.javacv.Frame frame = FRAME_CONVERTER.convert(outputFrame);
                        recorder.record(frame);

                        outputFrame.release();
                        kenBurnsFrame.release();

                        frameCounter++;
                        // Actualizar progreso: 8% - 95%
                        int progress = 8 + (int) ((frameCounter * 100.0 / totalFrames) * 0.87);
                        progressService.update(sessionId, progress,
                                "Generando fotograma " + frameCounter + " de " + totalFrames);
                    }

                    enhancedPhoto.release();
                }

                // 5. Finalizar codificación
                progressService.update(sessionId, 97, "Codificando video final...");
                recorder.stop();
                recorder.release();
                log.info("Video generado: {}", videoPath);
            }

            // 6. Liberar memoria de las fotos
            for (Mat mat : photoMats) {
                mat.release();
            }
            cleanupStaging(images);

            progressService.markCompleted(sessionId, videoFilename);
            return CompletableFuture.completedFuture(videoFilename);

        } catch (Exception e) {
            log.error("Error generando video", e);
            progressService.markFailed(sessionId, e.getMessage() != null ? e.getMessage() : "Error desconocido");
            throw e;
        }
    }

    /**
     * Crea el FFmpegFrameRecorder configurado con H.264.
     */
    private FFmpegFrameRecorder createRecorder(String path, int width, int height, int fps) {
        FFmpegFrameRecorder recorder = new FFmpegFrameRecorder(path, width, height);
        recorder.setVideoCodec(org.bytedeco.ffmpeg.global.avcodec.AV_CODEC_ID_H264);
        recorder.setFormat("mp4");
        recorder.setFrameRate(fps);
        recorder.setVideoQuality(0);
        recorder.setVideoBitrate(8_000_000); // 8 Mbps para buena calidad
        recorder.setPixelFormat(org.bytedeco.ffmpeg.global.avutil.AV_PIX_FMT_YUV420P);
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
}