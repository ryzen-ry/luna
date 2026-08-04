package com.experimento.luna;

import org.springframework.boot.SpringApplication;
import org.springframework.boot.autoconfigure.SpringBootApplication;
import org.springframework.scheduling.annotation.EnableAsync;

@SpringBootApplication
@EnableAsync
public class LunaApplication {

	public static void main(String[] args) {
		SpringApplication.run(LunaApplication.class, args);
	}

}