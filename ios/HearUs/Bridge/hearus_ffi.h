#ifndef HEARUS_FFI_H
#define HEARUS_FFI_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

bool hearus_init(const char *data_dir, const char *resource_dir);
void hearus_free_string(char *ptr);

char *hearus_get_status_json(void);
char *hearus_list_voices_json(void);

bool hearus_set_listening(bool listening);
bool hearus_toggle_voice(const char *id);
bool hearus_select_all_voices(void);
bool hearus_clear_guests(void);
bool hearus_update_settings_json(const char *settings_json);

bool hearus_start_enrollment(const char *target_profile_id);
bool hearus_cancel_enrollment(void);
char *hearus_finish_enrollment_json(const char *name, bool is_self, bool append);

char *hearus_save_guest_json(const char *guest_id, const char *name, bool is_self);
char *hearus_rename_voice_json(const char *id, const char *name);
char *hearus_set_self_voice_json(const char *id, bool is_self);
bool hearus_delete_voice(const char *id);
bool hearus_play_voice_preview(const char *id);

#ifdef __cplusplus
}
#endif

#endif // HEARUS_FFI_H
