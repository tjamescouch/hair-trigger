plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "com.tjamescouch.hairtrigger"
    compileSdk = 35

    defaultConfig {
        applicationId = "com.tjamescouch.hairtrigger"
        minSdk = 31
        targetSdk = 35
        versionCode = 1
        versionName = "1.0"
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
        debug {
            isDebuggable = true
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }

    packaging {
        resources.excludes += setOf("**/*.npz", "**/*.partial")
    }
}

dependencies {
    implementation("androidx.webkit:webkit:1.12.1")
    implementation("androidx.activity:activity-ktx:1.9.3")
}

val copyWebAssets = tasks.register<Copy>("copyWebAssets") {
    val webRoot = rootProject.projectDir.resolve("../files/web")
    from(webRoot)
    into(layout.projectDirectory.dir("src/main/assets"))
    exclude("**/*.npz", "**/*.partial", "**/.DS_Store")
    doFirst {
        if (!webRoot.resolve("index.html").isFile) {
            throw GradleException("files/web/index.html is missing. Run: cd src && npm run build:web")
        }
        delete(layout.projectDirectory.dir("src/main/assets"))
    }
}

tasks.named("preBuild").configure {
    dependsOn(copyWebAssets)
}
