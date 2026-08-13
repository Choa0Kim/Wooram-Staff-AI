FROM gradle:8.14.3-jdk17 AS build
WORKDIR /workspace
COPY build.gradle settings.gradle ./
COPY src src
RUN gradle clean bootJar --no-daemon

FROM eclipse-temurin:17.0.16_8-jre
WORKDIR /app
COPY --from=build /workspace/build/libs/*.jar app.jar
EXPOSE 8080
ENTRYPOINT ["java", "-jar", "/app/app.jar"]
