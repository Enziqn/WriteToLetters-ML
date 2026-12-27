# CMakeList.txt : CMake project for EMNIST Project, include source and define
# project specific logic here.
#
cmake_minimum_required (VERSION 3.8)

# Enable Hot Reload for MSVC compilers if supported.
if (POLICY CMP0141)
  cmake_policy(SET CMP0141 NEW)
  set(CMAKE_MSVC_DEBUG_INFORMATION_FORMAT "$<IF:$<AND:$<C_COMPILER_ID:MSVC>,$<CXX_COMPILER_ID:MSVC>>,$<$<CONFIG:Debug,RelWithDebInfo>:EditAndContinue>,$<$<CONFIG:Debug,RelWithDebInfo>:ProgramDatabase>>")
endif()

project ("EMNIST Project")

add_library(EMNISTCore STATIC
  src/Activation.cpp
  src/Backprop.cpp
  src/ConvNN.cpp
  src/ConvTraining.cpp
  src/DataManip.cpp
  src/LetterCanvas.cpp
  src/Model.cpp
  src/StandardNN.cpp
  include/Activation.h
  include/Backprop.h
  include/ConvNN.h
  include/DataManip.h
  include/LayerData.h
  include/LetterCanvas.h
  include/Model.h
  include/StandardNN.h)
target_include_directories(EMNISTCore PUBLIC include)

if (CMAKE_VERSION VERSION_GREATER 3.12)
  target_compile_features(EMNISTCore PUBLIC cxx_std_20)
endif()

add_executable(CMakeTarget src/main.cpp include/ModelPresets.h)
target_link_libraries(CMakeTarget PRIVATE EMNISTCore)
if(WIN32)
  target_sources(CMakeTarget PRIVATE src/LetterPad.cpp include/LetterPad.h)
  target_link_libraries(CMakeTarget PRIVATE user32 gdi32 dwmapi)
endif()
target_compile_definitions(CMakeTarget PRIVATE
  EMNIST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data"
  EMNIST_MODEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/models")

include(CTest)
if(BUILD_TESTING)
  add_executable(BackpropTests tests/BackpropTests.cpp)
  target_link_libraries(BackpropTests PRIVATE EMNISTCore)
  add_test(NAME BackpropGradients COMMAND BackpropTests)
endif()
