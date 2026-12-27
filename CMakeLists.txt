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
  DataManip.cpp DataManip.h
  LayerData.h
  Activation.cpp Activation.h
  Backprop.cpp Backprop.h
  ConvNN.cpp ConvNN.h ConvTraining.cpp
  LetterCanvas.cpp LetterCanvas.h
  Model.cpp Model.h
  StandardNN.cpp StandardNN.h)

if (CMAKE_VERSION VERSION_GREATER 3.12)
  target_compile_features(EMNISTCore PUBLIC cxx_std_20)
endif()

add_executable(CMakeTarget "EMNIST Project.cpp" "EMNIST Project.h")
target_link_libraries(CMakeTarget PRIVATE EMNISTCore)
if(WIN32)
  target_sources(CMakeTarget PRIVATE LetterPad.cpp LetterPad.h)
  target_link_libraries(CMakeTarget PRIVATE user32 gdi32 dwmapi)
endif()
target_compile_definitions(CMakeTarget PRIVATE
  EMNIST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data"
  EMNIST_MODEL_DIR="${CMAKE_CURRENT_SOURCE_DIR}/models")

include(CTest)
if(BUILD_TESTING)
  add_executable(BackpropTests BackpropTests.cpp)
  target_link_libraries(BackpropTests PRIVATE EMNISTCore)
  add_test(NAME BackpropGradients COMMAND BackpropTests)
endif()
