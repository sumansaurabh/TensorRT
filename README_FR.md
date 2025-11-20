[![Licence](https://img.shields.io/badge/Licence-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0) [![Documentation](https://img.shields.io/badge/TensorRT-documentation-brightgreen.svg)](https://docs.nvidia.com/deeplearning/sdk/tensorrt-developer-guide/index.html) [![Feuille de route](https://img.shields.io/badge/Roadmap-Q1_2025-brightgreen.svg)](documents/tensorrt_roadmap_2025q1.pdf)

# Logiciel Open Source TensorRT

Ce dépôt contient les composants Open Source Software (OSS) de NVIDIA TensorRT. Il comprend les sources des plugins TensorRT et de l'analyseur ONNX, ainsi que des exemples d'applications démontrant l'utilisation et les capacités de la plateforme TensorRT. Ces composants logiciels open source constituent un sous-ensemble de la version General Availability (GA) de TensorRT avec quelques extensions et corrections de bugs.

- Pour les contributions de code à TensorRT-OSS, veuillez consulter notre [Guide de contribution](CONTRIBUTING.md) et nos [Directives de codage](CODING-GUIDELINES.md).
- Pour un résumé des nouveautés et mises à jour livrées avec les versions TensorRT-OSS, veuillez vous référer au [Journal des modifications](CHANGELOG.md).
- Pour les demandes commerciales, veuillez contacter [researchinquiries@nvidia.com](mailto:researchinquiries@nvidia.com)
- Pour les demandes de presse et autres, veuillez contacter Hector Marinez à [hmarinez@nvidia.com](mailto:hmarinez@nvidia.com)

Besoin d'un support entreprise ? Le support mondial NVIDIA est disponible pour TensorRT avec la [suite logicielle NVIDIA AI Enterprise](https://www.nvidia.com/en-us/data-center/products/ai-enterprise/). Découvrez [NVIDIA LaunchPad](https://www.nvidia.com/en-us/launchpad/ai/ai-enterprise/) pour un accès gratuit à un ensemble de laboratoires pratiques avec TensorRT hébergés sur l'infrastructure NVIDIA.

Rejoignez la [communauté TensorRT et Triton](https://www.nvidia.com/en-us/deep-learning-ai/triton-tensorrt-newsletter/) et restez informé des dernières mises à jour de produits, corrections de bugs, contenus, meilleures pratiques et plus encore.

# Package Python TensorRT précompilé

Nous fournissons le package Python TensorRT pour une installation facile. \
Pour l'installer :

```bash
pip install tensorrt
```

Vous pouvez ignorer la section **Compilation** pour profiter de TensorRT avec Python.

# Compilation

## Prérequis

Pour compiler les composants TensorRT-OSS, vous aurez d'abord besoin des packages logiciels suivants.

**Version GA de TensorRT**

- TensorRT v10.14.1.48
  - Disponible via les liens de téléchargement directs listés ci-dessous

**Packages système**

- [CUDA](https://developer.nvidia.com/cuda-toolkit)
  - Versions recommandées :
  - cuda-13.0.0
  - cuda-12.9.0
- [CUDNN (optionnel)](https://developer.nvidia.com/cudnn)
  - cuDNN 8.9
- [GNU make](https://ftp.gnu.org/gnu/make/) >= v4.1
- [cmake](https://github.com/Kitware/CMake/releases) >= v3.31
- [python](https://www.python.org/downloads/) >= v3.10, <= v3.13.x
- [pip](https://pypi.org/project/pip/#history) >= v19.0
- Utilitaires essentiels
  - [git](https://git-scm.com/downloads), [pkg-config](https://www.freedesktop.org/wiki/Software/pkg-config/), [wget](https://www.gnu.org/software/wget/faq.html#download)

**Packages optionnels**

- Compilation conteneurisée
  - [Docker](https://docs.docker.com/install/) >= 19.03
  - [NVIDIA Container Toolkit](https://github.com/NVIDIA/nvidia-docker)
- Packages PyPI (pour les applications de démonstration/tests)
  - [onnx](https://pypi.org/project/onnx/)
  - [onnxruntime](https://pypi.org/project/onnxruntime/)
  - [tensorflow-gpu](https://pypi.org/project/tensorflow/) >= 2.5.1
  - [Pillow](https://pypi.org/project/Pillow/) >= 9.0.1
  - [pycuda](https://pypi.org/project/pycuda/) < 2021.1
  - [numpy](https://pypi.org/project/numpy/)
  - [pytest](https://pypi.org/project/pytest/)
- Outils de formatage de code (pour les contributeurs)

  - [Clang-format](https://clang.llvm.org/docs/ClangFormat.html)
  - [Git-clang-format](https://github.com/llvm-mirror/clang/blob/master/tools/clang-format/git-clang-format)

  > NOTE : Les packages [onnx-tensorrt](https://github.com/onnx/onnx-tensorrt), [cub](http://nvlabs.github.io/cub/) et [protobuf](https://github.com/protocolbuffers/protobuf.git) sont téléchargés avec TensorRT OSS et ne nécessitent pas d'installation.

## Téléchargement de la version TensorRT

1. #### Télécharger TensorRT OSS

   ```bash
   git clone -b main https://github.com/nvidia/TensorRT TensorRT
   cd TensorRT
   git submodule update --init --recursive
   ```

2. #### (Optionnel - si vous n'utilisez pas le conteneur TensorRT) Spécifier le chemin de la version GA de TensorRT

   Si vous utilisez le conteneur de compilation TensorRT OSS, les bibliothèques TensorRT sont préinstallées sous `/usr/lib/x86_64-linux-gnu` et vous pouvez ignorer cette étape.

   Sinon, téléchargez et extrayez la version GA de TensorRT depuis [NVIDIA Developer Zone](https://developer.nvidia.com) avec les liens directs ci-dessous :

   - [TensorRT 10.14.1.48 pour CUDA 13.0, Linux x86_64](https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.14.1/tars/TensorRT-10.14.1.48.Linux.x86_64-gnu.cuda-13.0.tar.gz)
   - [TensorRT 10.14.1.48 pour CUDA 12.9, Linux x86_64](https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.14.1/tars/TensorRT-10.14.1.48.Linux.x86_64-gnu.cuda-12.9.tar.gz)
   - [TensorRT 10.14.1.48 pour CUDA 13.0, Windows x86_64](https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.14.1/zip/TensorRT-10.14.1.48.Windows.win10.cuda-13.0.zip)
   - [TensorRT 10.14.1.48 pour CUDA 12.9, Windows x86_64](https://developer.nvidia.com/downloads/compute/machine-learning/tensorrt/10.14.1/zip/TensorRT-10.14.1.48.Windows.win10.cuda-12.9.zip)

   **Exemple : Ubuntu 22.04 sur x86-64 avec cuda-13.0**

   ```bash
   cd ~/Downloads
   tar -xvzf TensorRT-10.14.1.48.Linux.x86_64-gnu.cuda-13.0.tar.gz
   export TRT_LIBPATH=`pwd`/TensorRT-10.14.1.48
   ```

   **Exemple : Windows sur x86-64 avec cuda-12.9**

   ```powershell
   Expand-Archive -Path TensorRT-10.14.1.48.Windows.win10.cuda-12.9.zip
   $env:TRT_LIBPATH="$pwd\TensorRT-10.14.1.48\lib"
   ```

## Configuration de l'environnement de compilation

Pour les plateformes Linux, nous recommandons de générer un conteneur Docker pour compiler TensorRT OSS comme décrit ci-dessous. Pour les compilations natives, veuillez installer les _Packages système_ [prérequis](#prérequis).

1. #### Générer le conteneur de compilation TensorRT-OSS.

   **Exemple : Ubuntu 24.04 sur x86-64 avec cuda-13.0 (par défaut)**

   ```bash
   ./docker/build.sh --file docker/ubuntu-24.04.Dockerfile --tag tensorrt-ubuntu24.04-cuda13.0
   ```

   **Exemple : Rockylinux8 sur x86-64 avec cuda-13.0**

   ```bash
   ./docker/build.sh --file docker/rockylinux8.Dockerfile --tag tensorrt-rockylinux8-cuda13.0
   ```

   **Exemple : Ubuntu 24.04 compilation croisée pour Jetson (aarch64) avec cuda-13.0 (JetPack SDK)**

   ```bash
   ./docker/build.sh --file docker/ubuntu-cross-aarch64.Dockerfile --tag tensorrt-jetpack-cuda13.0
   ```

   **Exemple : Ubuntu 24.04 sur aarch64 avec cuda-13.0**

   ```bash
   ./docker/build.sh --file docker/ubuntu-24.04-aarch64.Dockerfile --tag tensorrt-aarch64-ubuntu24.04-cuda13.0
   ```

2. #### Lancer le conteneur de compilation TensorRT-OSS.
   **Exemple : Conteneur de compilation Ubuntu 24.04**
   ```bash
   ./docker/launch.sh --tag tensorrt-ubuntu24.04-cuda13.0 --gpus all
   ```
   > NOTE :
   > <br> 1. Utilisez le `--tag` correspondant au conteneur de compilation généré à l'étape 1.
   > <br> 2. [NVIDIA Container Toolkit](#prérequis) est requis pour l'accès GPU (exécution d'applications TensorRT) à l'intérieur du conteneur de compilation.
   > <br> 3. Le mot de passe `sudo` pour les conteneurs de compilation Ubuntu est 'nvidia'.
   > <br> 4. Spécifiez le numéro de port en utilisant `--jupyter <port>` pour lancer des notebooks Jupyter.
   > <br> 5. Une permission d'écriture sur ce dossier est requise car ce dossier sera monté à l'intérieur du conteneur Docker pour uid:gid de 1000:1000.

## Compilation de TensorRT-OSS

- Générer les Makefiles et compiler

  **Exemple : Compilation Linux (x86-64) avec cuda-13.0 par défaut**

  ```bash
  cd $TRT_OSSPATH
  mkdir -p build && cd build
  cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out
  make -j$(nproc)
  ```

  **Exemple : Compilation Linux (aarch64) avec cuda-13.0 par défaut**

  ```bash
  cd $TRT_OSSPATH
  mkdir -p build && cd build
  cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out -DCMAKE_TOOLCHAIN_FILE=$TRT_OSSPATH/cmake/toolchains/cmake_aarch64-native.toolchain
  make -j$(nproc)
  ```

  **Exemple : Compilation native sur Jetson Thor (aarch64) avec cuda-13.0**

  ```bash
  cd $TRT_OSSPATH
  mkdir -p build && cd build
  cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DTRT_OUT_DIR=`pwd`/out -DTRT_PLATFORM_ID=aarch64
  CC=/usr/bin/gcc make -j$(nproc)
  ```

  > NOTE : Le compilateur C doit être explicitement spécifié via CC= pour les compilations natives aarch64 de protobuf.

  **Exemple : Compilation croisée Ubuntu 24.04 pour Jetson Thor (aarch64) avec cuda-13.0 (JetPack)**

  ```bash
  cd $TRT_OSSPATH
  mkdir -p build && cd build
  cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DCMAKE_TOOLCHAIN_FILE=$TRT_OSSPATH/cmake/toolchains/cmake_aarch64_cross.toolchain
  make -j$(nproc)
  ```

  **Exemple : Compilation croisée Ubuntu 24.04 pour DriveOS (aarch64) avec cuda-13.0**

  ```bash
  cd $TRT_OSSPATH
  mkdir -p build && cd build
  cmake .. -DTRT_LIB_DIR=$TRT_LIBPATH -DCMAKE_TOOLCHAIN_FILE=$TRT_OSSPATH/cmake/toolchains/cmake_aarch64_dos_cross.toolchain
  make -j$(nproc)
  ```

  **Exemple : Compilations natives sur Windows (x86) avec cuda-13.0**

  ```bash
  cd $TRT_OSSPATH
  mkdir -p build
  cd -p build
  cmake .. -DTRT_LIB_DIR="$env:TRT_LIBPATH" -DTRT_OUT_DIR="$pwd\\out"
  msbuild TensorRT.sln /property:Configuration=Release -m:$env:NUMBER_OF_PROCESSORS
  ```

  > NOTE : La version CUDA par défaut utilisée par CMake est 13.0. Pour la remplacer, par exemple par 12.9, ajoutez `-DCUDA_VERSION=12.9` à la commande cmake.

- Les arguments de compilation CMake requis sont :
  - `TRT_LIB_DIR` : Chemin vers le répertoire d'installation de TensorRT contenant les bibliothèques.
  - `TRT_OUT_DIR` : Répertoire de sortie où les artefacts de compilation générés seront copiés.
- Arguments de compilation CMake optionnels :
  - `CMAKE_BUILD_TYPE` : Spécifie si les binaires générés sont pour la version release ou debug (contiennent des symboles de débogage). Les valeurs sont [`Release`] | `Debug`
  - `CUDA_VERSION` : La version de CUDA à cibler, par exemple [`12.9.9`].
  - `CUDNN_VERSION` : La version de cuDNN à cibler, par exemple [`8.9`].
  - `PROTOBUF_VERSION` : La version de Protobuf à utiliser, par exemple [`3.20.1`]. Note : Modifier ceci ne configurera pas CMake pour utiliser une version système de Protobuf, mais configurera CMake pour télécharger et essayer de compiler cette version.
  - `CMAKE_TOOLCHAIN_FILE` : Le chemin vers un fichier de chaîne d'outils pour la compilation croisée.
  - `BUILD_PARSERS` : Spécifie si les analyseurs doivent être compilés, par exemple [`ON`] | `OFF`. Si désactivé, CMake essaiera de trouver des versions précompilées des bibliothèques d'analyseur à utiliser pour compiler les exemples. D'abord dans `${TRT_LIB_DIR}`, puis sur le système. Si le type de compilation est Debug, il préférera les versions debug des bibliothèques avant les versions release si disponibles.
  - `BUILD_PLUGINS` : Spécifie si les plugins doivent être compilés, par exemple [`ON`] | `OFF`. Si désactivé, CMake essaiera de trouver une version précompilée de la bibliothèque de plugins à utiliser pour compiler les exemples. D'abord dans `${TRT_LIB_DIR}`, puis sur le système. Si le type de compilation est Debug, il préférera les versions debug des bibliothèques avant les versions release si disponibles.
  - `BUILD_SAMPLES` : Spécifie si les exemples doivent être compilés, par exemple [`ON`] | `OFF`.
  - `GPU_ARCHS` : Architectures GPU (SM) à cibler. Par défaut, nous générons du code CUDA pour tous les SM majeurs. Des versions SM spécifiques peuvent être spécifiées ici sous forme de liste séparée par des espaces entre guillemets pour réduire le temps de compilation et la taille du binaire. Le tableau des capacités de calcul des GPU NVIDIA peut être trouvé [ici](https://developer.nvidia.com/cuda-gpus). Exemples : - NVidia A100 : `-DGPU_ARCHS="80"` - Série RTX 50 : `-DGPU_ARCHS="120"` - Plusieurs SM : `-DGPU_ARCHS="80 120"`
  - `TRT_PLATFORM_ID` : Compilation bare-metal (contrairement à la compilation croisée conteneurisée). Options actuellement supportées : `x86_64` (par défaut).

# Références

## Ressources TensorRT

- [Page d'accueil développeur TensorRT](https://developer.nvidia.com/tensorrt)
- [Guide de démarrage rapide TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/quick-start-guide/index.html)
- [Guide du développeur TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/developer-guide/index.html)
- [Guide de support des exemples TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/sample-support-guide/index.html)
- [Outils ONNX TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/index.html#tools)
- [Forums de discussion TensorRT](https://devtalk.nvidia.com/default/board/304/tensorrt/)
- [Notes de version TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/release-notes/index.html)

## Problèmes connus

- Veuillez vous référer aux [Notes de version TensorRT](https://docs.nvidia.com/deeplearning/tensorrt/release-notes)
