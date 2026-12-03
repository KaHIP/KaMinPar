## @file tests/cmake/CheckComponentChoices.cmake
# @brief Checks built-in choices and rejection of removed selectors in the CLI.

execute_process(COMMAND "${APP}" --help
    RESULT_VARIABLE status OUTPUT_VARIABLE output ERROR_VARIABLE error)
if(NOT status EQUAL 0 OR output STREQUAL "")
    message(FATAL_ERROR "--help failed: ${error}")
endif()
foreach(choice IN LISTS HELP_CHOICES)
    if(NOT output MATCHES "${choice}")
        message(FATAL_ERROR "--help omits the built-in choice ${choice}")
    endif()
endforeach()
if(output MATCHES "[,\t =]custom([:,\t \r\n]|$)")
    message(FATAL_ERROR "--help advertises a removed component")
endif()

foreach(selector IN LISTS SELECTORS)
    execute_process(COMMAND "${APP}" "${selector}" custom --dump-config
        RESULT_VARIABLE status ERROR_VARIABLE error OUTPUT_QUIET)
    if(status EQUAL 0 OR NOT error MATCHES "custom")
        message(FATAL_ERROR "${selector} failed to reject the removed component: ${error}")
    endif()
endforeach()
