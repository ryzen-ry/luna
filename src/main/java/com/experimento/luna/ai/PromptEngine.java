package com.experimento.luna.ai;

import com.experimento.luna.model.MovementType;
import com.experimento.luna.model.TransitionType;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import org.springframework.stereotype.Service;

import java.text.Normalizer;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Interpreta las instrucciones en texto del usuario (en español, con algo de
 * inglés) y las convierte en directivas concretas para la generación del video.
 *
 * Ejemplos entendidos:
 *   "une la imagen 2 con la imagen 3"
 *   "combina la foto 1 y la foto 4"
 *   "la imagen 3 dura 5 segundos"
 *   "haz zoom en la foto 2"
 *   "paneo a la izquierda en la imagen 1"
 *   "sin transiciones entre todas"
 *   "fundido entre la imagen 2 y la 3"
 */
@Service
public class PromptEngine {

    private static final Logger log = LoggerFactory.getLogger(PromptEngine.class);

    public PromptDirectives parse(String instructions) {
        PromptDirectives d = new PromptDirectives();
        if (instructions == null || instructions.isBlank()) {
            return d;
        }
        String text = normalize(instructions);

        detectGlobalTransitions(d, text);
        detectMerges(d, text);
        detectDurations(d, text);
        detectMovements(d, text);
        detectPerPairTransitions(d, text);

        log.info("Prompt interpretado: {} foto(s), {} transición(es), {} fusión(es), globalTrans={}, globalMov={}",
                d.photos.size(), d.transitions.size(), d.merges.size(),
                d.globalTransition, d.globalMovement);
        return d;
    }

    private void detectGlobalTransitions(PromptDirectives d, String text) {
        if (contains(text, "sin transicion") || contains(text, "sin fundido")
                || contains(text, "ninguna transicion") || contains(text, "corte directo")
                || contains(text, "no transicion")) {
            d.globalTransition = TransitionType.NONE;
        } else if (contains(text, "fundido") || contains(text, "fade")) {
            d.globalTransition = TransitionType.FADE;
        } else if (contains(text, "deslizar izquierda") || contains(text, "slide left")) {
            d.globalTransition = TransitionType.SLIDE_LEFT;
        } else if (contains(text, "deslizar derecha") || contains(text, "slide right")) {
            d.globalTransition = TransitionType.SLIDE_RIGHT;
        } else if (contains(text, "deslizar arriba") || contains(text, "slide up")) {
            d.globalTransition = TransitionType.SLIDE_UP;
        } else if (contains(text, "deslizar abajo") || contains(text, "slide down")) {
            d.globalTransition = TransitionType.SLIDE_DOWN;
        }
    }

    private void detectMerges(PromptDirectives d, String text) {
        Pattern p = Pattern.compile(
                "(?:une|combina|fusiona|fusionar|fusion|mezcla|junta|unia|unir)\\s+"
                        + "(?:la\\s+|las\\s+)?(?:imagen|imagenes|foto|fotos)\\s*(\\d+)\\s+"
                        + "(?:con|y|e)\\s+(?:la\\s+|las\\s+)?(?:imagen|imagenes|foto|fotos)?\\s*(\\d+)");
        Matcher m = p.matcher(text);
        while (m.find()) {
            PromptDirectives.MergeDirective md = new PromptDirectives.MergeDirective();
            md.a = Integer.parseInt(m.group(1)) - 1;
            md.b = Integer.parseInt(m.group(2)) - 1;
            if (md.a >= 0 && md.b >= 0 && md.a != md.b) {
                d.merges.add(md);
            }
        }
    }

    private void detectDurations(PromptDirectives d, String text) {
        // "la imagen 2 dura 5 segundos", "la foto 3 dura 4 seg", "foto 1 durante 6 segundos"
        Pattern p = Pattern.compile(
                "(?:imagen|imagenes|foto|fotos)\\s*(\\d+)\\s*"
                        + "(?:dura|durante|por|aprox)\\s*(\\d+(?:\\.\\d+)?)\\s*(?:segundos?|seg)?");
        Matcher m = p.matcher(text);
        while (m.find()) {
            int idx = Integer.parseInt(m.group(1)) - 1;
            double duration = Double.parseDouble(m.group(2));
            if (idx >= 0 && duration >= 1 && duration <= 60) {
                PromptDirectives.PhotoDirective pd = d.photos.computeIfAbsent(idx,
                        i -> new PromptDirectives.PhotoDirective());
                pd.hasDuration = true;
                pd.duration = duration;
            }
        }
    }

    private void detectMovements(PromptDirectives d, String text) {
        // Buscar referencias a fotos concretas ("imagen 2", "foto 4", ...) y
        // analizar el contexto alrededor para detectar el movimiento pedido.
        Pattern numPat = Pattern.compile("(?:imagen|imagenes|foto|fotos)\\s*(\\d+)");
        Matcher nm = numPat.matcher(text);
        boolean anyPhotoRef = false;
        while (nm.find()) {
            int idx = Integer.parseInt(nm.group(1)) - 1;
            if (idx < 0) {
                continue;
            }
            anyPhotoRef = true;
            int start = Math.max(0, nm.start() - 40);
            int end = Math.min(text.length(), nm.end() + 40);
            MovementType mt = detectMovementKeyword(text, start, end);
            if (mt != null) {
                PromptDirectives.PhotoDirective pd = d.photos.computeIfAbsent(idx,
                        i -> new PromptDirectives.PhotoDirective());
                pd.movement = mt;
                pd.hasMovement = true;
            }
        }

        // Movimiento global si no se menciona ninguna foto concreta
        if (!anyPhotoRef) {
            MovementType mt = detectMovementKeyword(text, 0, text.length());
            if (mt != null) {
                d.globalMovement = mt;
            }
        }
    }

    private void detectPerPairTransitions(PromptDirectives d, String text) {
        // "fundido entre la imagen 2 y la 3", "transición deslizar entre foto 1 y foto 2"
        Pattern p = Pattern.compile(
                "entre\\s+(?:la\\s+|las\\s+)?(?:imagen|imagenes|foto|fotos)\\s*(\\d+)\\s*"
                        + "(?:y|e)\\s+(?:la\\s+|las\\s+)?(?:imagen|imagenes|foto|fotos)?\\s*(\\d+)");
        Matcher m = p.matcher(text);
        while (m.find()) {
            int a = Integer.parseInt(m.group(1)) - 1;
            int b = Integer.parseInt(m.group(2)) - 1;
            if (a < 0 || b < 0 || Math.abs(b - a) != 1) {
                continue;
            }
            TransitionType type = detectTransitionKeyword(text, m.start(), m.end());
            if (type == null) {
                type = TransitionType.FADE;
            }
            int from = Math.min(a, b);
            PromptDirectives.TransitionDirective td = new PromptDirectives.TransitionDirective();
            td.type = type;
            d.transitions.put(from, td);
        }
    }

    private MovementType detectMovementKeyword(String text, int start, int end) {
        String sub = text.substring(start, Math.min(end, text.length()));

        // Primero lo específico, luego lo genérico
        if (contains(sub, "zoom out") || contains(sub, "alejar") || contains(sub, "alejamiento")
                || contains(sub, "encoger") || contains(sub, "reducir")) {
            return MovementType.ZOOM_OUT;
        }
        if (contains(sub, "zoom in") || contains(sub, "zoom") || contains(sub, "acercar")
                || contains(sub, "acercamiento") || contains(sub, "ampliar") || contains(sub, "aproximar")) {
            return MovementType.ZOOM_IN;
        }
        if (contains(sub, "izquierda") || contains(sub, "izq") || contains(sub, "left")) {
            return MovementType.PAN_LEFT;
        }
        if (contains(sub, "derecha") || contains(sub, "der") || contains(sub, "right")) {
            return MovementType.PAN_RIGHT;
        }
        if (contains(sub, "arriba")) {
            return MovementType.PAN_UP;
        }
        if (contains(sub, "abajo")) {
            return MovementType.PAN_DOWN;
        }
        if (contains(sub, "aleatorio") || contains(sub, "random")) {
            return MovementType.RANDOM;
        }
        // "paneo"/"pan"/"mover" sin dirección -> paneo a la derecha por defecto
        if (contains(sub, "paneo") || contains(sub, "panning") || contains(sub, "desplazar")
                || contains(sub, "desplazamiento") || contains(sub, "movimiento") || contains(sub, "mover")) {
            return MovementType.PAN_RIGHT;
        }
        return null;
    }

    private TransitionType detectTransitionKeyword(String text, int start, int end) {
        String sub = text.substring(start, Math.min(end, text.length()));
        if (contains(sub, "fundido") || contains(sub, "fade")) {
            return TransitionType.FADE;
        }
        if (contains(sub, "izquierda") || contains(sub, "left")) {
            return TransitionType.SLIDE_LEFT;
        }
        if (contains(sub, "derecha") || contains(sub, "right")) {
            return TransitionType.SLIDE_RIGHT;
        }
        if (contains(sub, "arriba") || contains(sub, "up")) {
            return TransitionType.SLIDE_UP;
        }
        if (contains(sub, "abajo") || contains(sub, "down")) {
            return TransitionType.SLIDE_DOWN;
        }
        if (contains(sub, "ninguna") || contains(sub, "sin") || contains(sub, "corte")) {
            return TransitionType.NONE;
        }
        return null;
    }

    private static boolean contains(String text, String keyword) {
        return text != null && text.contains(keyword);
    }

    private static String normalize(String input) {
        String s = Normalizer.normalize(input, Normalizer.Form.NFD);
        s = s.replaceAll("\\p{M}", ""); // elimina acentos
        s = s.toLowerCase(Locale.ROOT);
        s = s.replaceAll("[\\n\\r\\t]+", " ");
        return s;
    }
}