-- Grey "ghost text" completion for C++ (needs Neovim 0.10+)
-- Tab accepts, keep typing to ignore, Ctrl-L asks again
local dir = "/mnt/external/BACKUP/nano_gpt/micro_gpt_rs"
local bin = dir .. "/target/release/micro_gpt_rs"

local ns = vim.api.nvim_create_namespace("nanogpt")
local timer = (vim.uv or vim.loop).new_timer()
local job, shown -- running model process, suggestion on screen
local request_id = 0

local function clear()
  request_id = request_id + 1 -- anything still running is now out of date
  timer:stop()
  if job then
    job:kill(9)
    job = nil
  end
  if shown then
    pcall(vim.api.nvim_buf_del_extmark, shown.buf, ns, shown.mark)
    shown = nil
  end
end

local function request()
  if not vim.api.nvim_get_mode().mode:match("^i") then
    return
  end
  local buf = vim.api.nvim_get_current_buf()
  local row, col = unpack(vim.api.nvim_win_get_cursor(0))
  local lines = vim.api.nvim_buf_get_lines(buf, math.max(0, row - 16), row, false)
  if col < #lines[#lines] then
    return -- only suggest at the end of a line
  end
  local prompt = table.concat(lines, "\n"):sub(-192)
  if not prompt:match("%S") then
    return
  end

  local id = request_id
  job = vim.system({ bin, prompt, "60", "0.2", "line" }, { cwd = dir, text = true, timeout = 5000 }, function(result)
    vim.schedule(function()
      if id ~= request_id or result.code ~= 0 then
        return
      end
      job = nil
      local text = (result.stdout or ""):gsub("[\r\n]+$", "")
      if not text:match("%S") then
        return
      end
      local mark = vim.api.nvim_buf_set_extmark(buf, ns, row - 1, col, {
        virt_text = { { text, "Comment" } },
        virt_text_pos = "inline",
      })
      shown = { buf = buf, mark = mark, text = text }
    end)
  end)
end

-- wait for a short pause in typing before asking the model
local function schedule()
  clear()
  timer:start(300, 0, vim.schedule_wrap(request))
end

local function accept()
  if not shown then
    local tab = vim.api.nvim_replace_termcodes("<Tab>", true, false, true)
    vim.api.nvim_feedkeys(tab, "n", false) -- no suggestion: a normal Tab
    return
  end
  local text = shown.text
  clear()
  vim.api.nvim_put({ text }, "c", false, true)
end

local group = vim.api.nvim_create_augroup("nanogpt", { clear = true })

vim.api.nvim_create_autocmd("FileType", {
  group = group,
  pattern = "cpp",
  callback = function(event)
    local buf = event.buf
    vim.keymap.set("i", "<Tab>", accept, { buffer = buf, desc = "nanogpt accept" })
    vim.keymap.set("i", "<C-l>", function()
      clear()
      request()
    end, { buffer = buf, desc = "nanogpt suggest" })
    vim.api.nvim_create_autocmd({ "InsertEnter", "TextChangedI", "CursorMovedI" }, {
      group = group,
      buffer = buf,
      callback = schedule,
    })
    vim.api.nvim_create_autocmd({ "InsertLeave", "BufLeave" }, { group = group, buffer = buf, callback = clear })
  end,
})
